"""Block: FastICA artifact removal — split the channels into independent components and remove some of them.

FastICA (scikit-learn) is fitted on the good channels and on clean samples only (bad channels and
bad intervals are left out). It learns from a sample of the recording, not from every sample: at most
200 000 clean samples spread evenly over it (MAX_FIT_SAMPLES); the components found are then applied to the
whole recording. The fit is deterministic (fixed random seed). Components are numbered by size: IC1 explains
the most variance.

Outputs
  * out: the signal with the removed components subtracted from the good channels (bad channels are
    passed through unchanged). Only the removed components are subtracted, so nothing else is lost
    even when fewer components than channels are used.
  * sources: the component time courses (channels 1..n named IC1..ICn, unit variance), to look at in
    a view and decide which ones to remove.
  * labels (with Classify components on): one row per component with its class, what the class was
    decided on (ICLabel: the probability of every class; electrode rules: the measures) and whether
    it was removed.

Which components are removed
  * Remove components: ticked in the editor window (double-click the block), which lists IC1..ICn with
    a preview of each component and its correlation with the reference channel (stored as "1, 3").
  * Automatic: with a reference channel (picked from the input's channels, e.g. an EOG / ECG channel or
    a channel next to the stimulation site), every component whose correlation with that channel is at
    least the threshold (absolute value) is removed too.
  * Classify components: every component whose class is one of the chosen classes is removed too.
      - Electrode array (_ic_rules.py): rules on each component's spectrum, rhythm and spread over the
        channels, for probes / mesh / depth electrodes without head positions (e.g. rat STN). Classes:
        Neural, Line noise, Heart, Muscle, Channel noise, Other.
      - ICLabel (_iclabel.py, packages mne-icalabel + onnxruntime): the EEGLAB network, scalp EEG only
        (channels named Fp1, Cz, ...). Removes a component only with at least the minimum probability.

A long signal still in its file (LazyArray, large recordings): only the fitting samples are read (the same ones),
and "out" and "sources" are ComputedArrays computed when read, CHUNK samples at a time exactly as the whole
computation does (the same result bit for bit). Classifying looks at every component over the whole recording,
so with Classify components on the whole signal is computed in memory (when it fits).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from nims.api import (ComputedArray, LazyArray, Pick, SignalData, TableData, channel_options, good_rows, param,
                      processor, to_dict, warn)
from nims.modlib.internal.preprocess import ic_rules as _ic_rules, iclabel as _iclabel
from nims.modlib.internal.preprocess.shared import clean_samples, find_channel, parse_numbers

BLOCK_NAME = "FastICA artifact removal"
OFF, ELECTRODE, ICLABEL = "Off", "Electrode array (no positions)", "ICLabel (scalp EEG)"
MAX_FIT_SAMPLES = 200_000
SEED = 0
CHUNK = 1 << 18


def n_components_for(x, n_components: int) -> int:
    """Number of components the block will fit on `x` (for the editor's component list)."""
    return min(int(n_components) or len(good_rows(x)), len(good_rows(x)))


def component_options(inputs: dict, p) -> list[tuple[str, str]]:
    x = inputs.get("in")
    if not isinstance(x, SignalData):
        return []
    return [(str(j), f"IC{j}") for j in range(1, n_components_for(x, p.n_components) + 1)]


def components_text(value) -> str:
    nums = Pick("many").split(value)
    return ", ".join(f"IC{n}" for n in nums) if nums else "none"


def component_correlations(x: SignalData, sources: SignalData, ref_channel: str) -> np.ndarray:
    """Correlation of each component with the reference channel, on the same clean samples as the
    block's automatic removal (raises ValueError for an unknown or flat channel)."""
    idx = clean_samples(x, MAX_FIT_SAMPLES)
    ref = np.asarray(x.data[find_channel(x, ref_channel), idx], np.float64)
    if ref.std() == 0:
        raise ValueError(f'Reference channel "{ref_channel}" is flat.')
    S = np.asarray(sources.data[:, idx], np.float64)
    out = np.zeros(S.shape[0])
    for j in range(S.shape[0]):
        out[j] = np.corrcoef(S[j], ref)[0, 1] if S[j].std() > 0 else 0.0
    return out


@dataclass
class IcaParams:
    n_components: int = param(0, label="Components", min=0, help="Number of components (0 = one per good channel)")
    remove: str = param("", label="Remove components",
                        help="Components to remove (ticked in the editor window; none = keep all)",
                        pick=Pick("many", component_options, empty="none", display=components_text))
    ref_channel: str = param("", label="Reference channel",
                             help="Automatic removal: the channel the artifact shows on (none = off)",
                             pick=Pick("one", channel_options("in"), empty="(none: automatic removal off)",
                                       display=lambda v: str(v).strip() or "off"))
    threshold: float = param(0.7, label="Correlation threshold", min=0.0, max=1.0, decimals=2,
                             help="Automatic removal: remove components with |correlation| at least this",
                             show=lambda p: bool(str(p.ref_channel).strip()))
    classify: str = param(OFF, label="Classify components", choices=[OFF, ELECTRODE, ICLABEL],
                          help="Electrode array: rules for probes / mesh / depth electrodes (no positions "
                               "needed). ICLabel: scalp EEG only, channels named Fp1, Cz, ...")
    rules_remove: str = param(", ".join(_ic_rules.DEFAULT_REMOVE), label="Remove classes",
                              help="Remove the components classified as one of these",
                              pick=Pick("many", lambda inputs, p: _ic_rules.CLASSES, empty="none (label only)"),
                              show=lambda p: p.classify == ELECTRODE)
    line_freq: float = param(60.0, label="Line frequency", choices=[60.0, 50.0],
                             help="Mains frequency of the recording site (Korea: 60 Hz)",
                             show=lambda p: p.classify == ELECTRODE)
    iclabel_remove: str = param(", ".join(_iclabel.ARTIFACT_CLASSES), label="Remove classes",
                                help="ICLabel: remove the components labelled as one of these",
                                pick=Pick("many", lambda inputs, p: _iclabel.CLASSES, empty="none (label only)"),
                                show=lambda p: p.classify == ICLABEL)
    iclabel_threshold: float = param(0.8, label="Minimum probability", min=0.0, max=1.0, decimals=2,
                                     help="ICLabel: remove a component only if its label is at least this likely",
                                     show=lambda p: p.classify == ICLABEL and bool(str(p.iclabel_remove).strip()))
    max_iter: int = param(1000, label="Max iterations", min=10, max=100000)


def _outputs(p: IcaParams) -> dict:
    return {"out": SignalData, "sources": SignalData, **({"labels": TableData} if p.classify != OFF else {})}


def _chosen(text: str, classes: list[str]) -> set[str]:
    chosen = {c.lower() for c in Pick("many").split(text)}
    unknown = sorted(chosen - {c.lower() for c in classes})
    if unknown:
        raise ValueError(f"Remove classes: unknown {', '.join(unknown)} (choose from {', '.join(classes)}).")
    return chosen


def iclabel_table(probs: np.ndarray, removed: list[int]) -> TableData:
    """One row per component: label (most likely class), its probability, every class, removed."""
    classes = _iclabel.CLASSES
    rows = []
    for j, pr in enumerate(probs):
        best = int(np.argmax(pr))
        rows.append({"component": f"IC{j + 1}", "label": classes[best], "probability": round(float(pr[best]), 4),
                     **{c: round(float(v), 4) for c, v in zip(classes, pr)}, "removed": j + 1 in removed})
    return TableData.from_records(rows, columns=["component", "label", "probability", *classes, "removed"])


def rules_table(labels: list[str], measures: list[dict], removed: list[int]) -> TableData:
    """One row per component: class, the measures it was decided on, removed."""
    rows = [{"component": f"IC{j + 1}", "label": lab, **{k: round(float(m[k]), 4) for k in _ic_rules.MEASURES},
             "removed": j + 1 in removed} for j, (lab, m) in enumerate(zip(labels, measures))]
    return TableData.from_records(rows, columns=["component", "label", *_ic_rules.MEASURES, "removed"])


def fit_ica(X: np.ndarray, k: int, max_iter: int):
    """Fit FastICA on X (n_samples, n_channels). Returns (unmixing W, mixing A, mean), sorted by size."""
    from sklearn.decomposition import FastICA
    from sklearn.exceptions import ConvergenceWarning
    ica = FastICA(n_components=k, whiten="unit-variance", random_state=SEED, max_iter=max_iter)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        ica.fit(X)
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        warn(f"ICA did not fully converge in {max_iter} iterations: raise Max iterations or use fewer components.")
    W, A, mean = ica.components_, ica.mixing_, ica.mean_
    # sources have unit variance, so a component's size is the norm of its mixing column
    order = np.argsort(-np.linalg.norm(A, axis=0), kind="stable")
    W, A = W[order], A[:, order]
    sign = np.sign(A[np.abs(A).argmax(axis=0), np.arange(A.shape[1])])   # largest weight positive
    sign[sign == 0] = 1
    return W * sign[:, None], A * sign[None, :], mean


def _chunks(x, a: int, b: int):
    """(c0, c1, samples c0..c1 of x) of the whole CHUNKs covering a..b, as the whole computation cuts them."""
    for c0 in range(a // CHUNK * CHUNK, b, CHUNK):
        c1 = min(x.shape[1], c0 + CHUNK)
        yield c0, c1, x.read(None, c0, c1)


def _joined(parts, out_rows):
    y = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)
    return y if out_rows is None else y[np.asarray(out_rows, np.int64)]


def sources_part(x, out_rows, a: int, b: int, rows, W, mean) -> np.ndarray:
    """Samples a..b of the components — ComputedArray's compute function."""
    parts = []
    for c0, c1, y in _chunks(x, a, b):
        S = (W @ (np.asarray(y[rows, :], np.float64) - mean[:, None])).astype(np.float32)
        parts.append(S[:, max(a, c0) - c0:min(b, c1) - c0])
    return _joined(parts, out_rows)


def cleaned_part(x, out_rows, a: int, b: int, rows, W, mean, A, sel) -> np.ndarray:
    """Samples a..b of the signal with the chosen components removed — ComputedArray's compute function."""
    parts = []
    for c0, c1, y in _chunks(x, a, b):
        S = (W @ (np.asarray(y[rows, :], np.float64) - mean[:, None])).astype(np.float32)
        y[rows, :] -= (A[:, sel] @ S[sel, :]).astype(np.float32)
        parts.append(y[:, max(a, c0) - c0:min(b, c1) - c0])
    return _joined(parts, out_rows)


def memory(p: IcaParams, inputs) -> int:
    x = inputs.get("in")
    size = x.n_channels * x.n_samples * 4
    if not isinstance(x.data, LazyArray):
        return 3 * size
    fit = x.n_channels * min(x.n_samples, MAX_FIT_SAMPLES) * 8 * 4
    if p.classify != OFF:   # every component over the whole recording, and the output, in memory
        k = int(p.n_components) or x.n_channels
        return fit + 2 * size + k * x.n_samples * 4
    return fit + 4 * x.n_channels * CHUNK * 8


@processor(BLOCK_NAME, inputs={"in": SignalData}, outputs={"out": SignalData, "sources": SignalData},
           params=IcaParams, window=BLOCK_NAME, outputs_fn=_outputs, stream="two_pass", memory=memory)
def ica(p: IcaParams, **inputs) -> dict:
    """FastICA: remove chosen, reference-correlated or classified components; also outputs the components
    (and their classes)."""
    x: SignalData = inputs["in"]
    rows = good_rows(x)
    if len(rows) < 2:
        raise ValueError("ICA needs at least 2 good (not bad) channels.")
    k = int(p.n_components) or len(rows)
    if k > len(rows):
        warn(f"{k} components requested but only {len(rows)} good channels: using {len(rows)}.")
        k = len(rows)
    idx = clean_samples(x, MAX_FIT_SAMPLES)
    if len(idx) < 10 * k:
        raise ValueError(f"Only {len(idx)} clean samples to fit {k} components: use fewer components "
                         "or fewer bad intervals.")
    X = np.asarray(x.data[np.ix_(rows, idx)], np.float64).T
    if np.any(X.std(axis=0) == 0):
        raise ValueError("A good channel is constant (flat): mark it bad before ICA.")
    W, A, mean = fit_ica(X, k, p.max_iter)

    n = x.n_samples
    in_file = isinstance(x.data, LazyArray) and p.classify == OFF   # long signal: parts computed when read
    if in_file:
        S = ComputedArray(x.data, sources_part, (k, n), {"rows": list(rows), "W": W, "mean": mean}, chunk=CHUNK,
                          name=f"{BLOCK_NAME} sources")
    else:
        S = np.empty((k, n), np.float32)
        for a in range(0, n, CHUNK):
            S[:, a:a + CHUNK] = W @ (np.asarray(x.data[rows, a:a + CHUNK], np.float64) - mean[:, None])

    remove = parse_numbers(p.remove, "Remove components")
    out_of_range = [c for c in remove if not 1 <= c <= k]
    if out_of_range:
        raise ValueError(f"Remove components: {', '.join(map(str, out_of_range))} not in 1..{k}.")
    corr = {}
    if p.ref_channel.strip():
        ref = np.asarray(x.data[find_channel(x, p.ref_channel), idx], np.float64)
        if ref.std() == 0:
            raise ValueError(f'Reference channel "{p.ref_channel}" is flat.')
        Sfit = W @ (X.T - mean[:, None])
        r = np.array([np.corrcoef(Sfit[j], ref)[0, 1] for j in range(k)])
        corr = {f"IC{j + 1}": round(float(r[j]), 3) for j in range(k)}
        auto = [j + 1 for j in np.flatnonzero(np.abs(r) >= p.threshold)]
        if not auto:
            best = int(np.abs(r).argmax())
            warn(f"No component reaches |r| >= {p.threshold:g} with the reference channel "
                 f"(highest: IC{best + 1}, r = {r[best]:.2f}).")
        remove = list(dict.fromkeys(remove + auto))
    labels = None
    if p.classify == ICLABEL:
        probs = _iclabel.classify(x, rows, A, S)
        classes = _chosen(p.iclabel_remove, _iclabel.CLASSES)
        best = probs.argmax(axis=1)
        auto = [j + 1 for j in range(k) if _iclabel.CLASSES[best[j]].lower() in classes
                and probs[j, best[j]] >= p.iclabel_threshold]
        if classes and not auto:
            warn(f"ICLabel: no component is labelled {p.iclabel_remove} with probability >= "
                 f"{p.iclabel_threshold:g}.")
        remove = list(dict.fromkeys(remove + auto))
        labels = {"summary": {f"IC{j + 1}": f"{_iclabel.CLASSES[int(pr.argmax())]} {pr.max():.2f}"
                              for j, pr in enumerate(probs)},
                  "table": lambda removed: iclabel_table(probs, removed)}
    elif p.classify == ELECTRODE:
        classes = _chosen(p.rules_remove, _ic_rules.CLASSES)
        names, measures = _ic_rules.classify(A, S, x.fs, float(p.line_freq))
        auto = [j + 1 for j in range(k) if names[j].lower() in classes]
        if classes and not auto:
            warn(f"No component is classified as {p.rules_remove}.")
        remove = list(dict.fromkeys(remove + auto))
        labels = {"summary": {f"IC{j + 1}": names[j] for j in range(k)},
                  "table": lambda removed: rules_table(names, measures, removed)}
    elif p.classify != OFF:
        raise ValueError(f"Classify components: unknown method {p.classify!r}.")

    if in_file:
        y = x.data if not remove else ComputedArray(
            x.data, cleaned_part, x.data.shape,
            {"rows": list(rows), "W": W, "mean": mean, "A": A, "sel": np.array(remove) - 1}, chunk=CHUNK,
            name=BLOCK_NAME)
    else:
        y = np.array(x.data, dtype=np.float32, copy=True)
    if remove and not in_file:
        sel = np.array(remove) - 1
        for a in range(0, n, CHUNK):
            y[rows, a:a + CHUNK] -= (A[:, sel] @ S[sel, a:a + CHUNK]).astype(np.float32)
    elif not remove and not p.ref_channel.strip() and p.classify == OFF:
        warn("No component selected for removal: 'out' equals the input (look at 'sources' to choose).")

    step = {"op": BLOCK_NAME, **to_dict(p), "components": k, "removed": [f"IC{c}" for c in sorted(remove)],
            "fit_samples": int(len(idx)), "channels_used": [x.channels[r] for r in rows]}
    if corr:
        step["ref_correlation"] = corr
    if labels is not None:
        step["classes"] = labels["summary"]
    sources = SignalData(data=S, t0=x.t0, events=x.events.without_channels()[0],  # components are no electrodes
                         **dict(x.inherit(), channels=list(range(1, k + 1)), electrodes={},
                                channel_names=[f"IC{j}" for j in range(1, k + 1)], bad_channels=[],
                                history=list(x.history) + [dict(step, output="sources")]))
    out = {"out": x.derive(y, step), "sources": sources}
    if labels is not None:
        out["labels"] = labels["table"](remove)
    return out
