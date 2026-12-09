"""What the ICA artifact-removal blocks share (FastICA artifact removal, Extended Infomax ICA): their settings, which
components they remove, the label tables, and the run itself. A block gives its own fit (how the components are
found) and how many clean samples it learns from (private module: not a block).

run_ica(p, x, fit, ...) fits on the good channels and clean samples, then
  * out: the signal with the removed components subtracted from the good channels (bad channels pass through).
    Only the removed components are subtracted, so nothing else is lost even with fewer components than channels.
  * sources: the component time courses (IC1..ICn, unit variance), to look at and decide which to remove.
  * labels (with Classify components on): one row per component with its class and whether it was removed.
Removed: the ticked components, + those correlating with the reference channel at least the threshold, + those
classified as a chosen class (electrode rules: ic_rules.py; ICLabel: iclabel.py).

A long signal still in its file (LazyArray) with in_file=True: only the fitting samples are read, and "out" /
"sources" are ComputedArrays computed when read, `chunk` samples at a time exactly as the whole computation does
(the same result bit for bit). With Classify components on, the whole signal is computed in memory.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from nims.api import (ComputedArray, LazyArray, Pick, SignalData, TableData, channel_options, good_rows, param,
                      collect_warnings, to_dict, warn)
from nims.modlib.internal.preprocess import ic_rules as _ic_rules, iclabel as _iclabel
from nims.modlib.internal.spike.memo import ChannelMemo
from nims.modlib.internal.preprocess.shared import clean_samples, find_channel, parse_numbers

OFF, ELECTRODE, ICLABEL = "Off", "Electrode array (no positions)", "ICLabel (scalp EEG)"
CHUNK = 1 << 18
ALL = None      # max_fit_samples: every clean sample


def n_components_for(x, n_components: int) -> int:
    """Number of components the block will fit on `x` (for the editor's component list): as asked (0 = one per
    good channel), at most the good channels and the independent signals they hold (run_ica says why)."""
    rows = good_rows(x)
    return min(int(n_components) or len(rows), len(rows), signal_count(x))


def component_options(inputs: dict, p) -> list[tuple[str, str]]:
    x = inputs.get("in")
    if not isinstance(x, SignalData):
        return []
    return [(str(j), f"IC{j}") for j in range(1, n_components_for(x, p.n_components) + 1)]


def components_text(value) -> str:
    nums = Pick("many").split(value)
    return ", ".join(f"IC{n}" for n in nums) if nums else "none"


RANK_TOL = 1e-10     # a direction with less than this × the largest eigenvalue is a sum of the others, not a signal
SUM_TOL = 1e-3       # |sum of the channels| under this × the sum of their sizes (at 99 % of the samples): averaged
RANK_SAMPLES = 20000  # clean samples (spread evenly) the independent signals are counted on


def independent_signals(X: np.ndarray) -> int:
    """How many independent signals the channels of X (n_samples, n_channels) hold: after an average reference
    one fewer than the channels (their sum is zero; that direction keeps ~1e-15 of the largest, from rounding).
    Counted on the correlations, so a channel far larger than the others (a TTL, an aux in V) does not hide them.
    Constant channels hold none. float32 channels with large offsets (mV of DC before a high-pass) keep a rounding
    rest in their sum after the reference (~1e-10 of the variance, at the edge of RANK_TOL). So when the channels'
    sum is tiny against their sizes at nearly every sample (|Σ x| < SUM_TOL × Σ |x| at 99 % of them; channels
    that merely cancel on average cross zero now and then, where the ratio is large) the data is taken as
    average-referenced: the channels' mean is removed exactly (the rounding rest goes) and the count is made on
    that, so other ties (a bridged pair) still count too."""
    X = np.asarray(X, np.float64)
    sd = X.std(axis=0)
    live = sd > 0
    if live.sum() < 2:
        return int(live.sum())
    X = X[:, live]
    size = np.abs(X).sum(axis=1)
    ratio = np.abs(X.sum(axis=1)) / np.where(size > 0, size, 1.0)
    if np.percentile(ratio, 99) < SUM_TOL:
        X = X - X.mean(axis=1, keepdims=True)
        sd = X.std(axis=0)
        if (sd <= 0).any():
            X, sd = X[:, sd > 0], sd[sd > 0]
        if len(sd) < 2:
            return len(sd)
    else:
        sd = sd[live]
    Z = (X - X.mean(axis=0)) / sd
    ev = np.linalg.eigvalsh(Z.T @ Z / len(Z))
    return int(np.sum(ev > ev.max() * RANK_TOL))


_SIGNALS = ChannelMemo(1024 ** 2)   # independent signals per input array and clean samples


def signal_count(x) -> int:
    """independent_signals of x's good channels on RANK_SAMPLES of its clean samples (remembered per input), the
    same number for the block and its editor's component list."""
    rows = good_rows(x)
    bad_key = tuple(tuple(float(v) for v in iv) for iv in x.bad_intervals)
    key = (tuple(rows), bad_key, float(x.t0), float(x.fs), x.n_samples)

    def count():
        idx = fit_samples(x, RANK_SAMPLES)
        return independent_signals(x.data[np.ix_(rows, idx)].T) if len(rows) and len(idx) > len(rows) else len(rows)
    return _SIGNALS.get(x.data, key, count)


def fit_samples(x, max_fit_samples: int | None) -> np.ndarray:
    """The clean samples a block learns from: all of them, or at most `max_fit_samples` spread evenly."""
    return clean_samples(x, x.n_samples if max_fit_samples is None else max_fit_samples)


def component_correlations(x: SignalData, sources: SignalData, ref_channel: str,
                           max_fit_samples: int | None = ALL) -> np.ndarray:
    """Correlation of each component with the reference channel, on the same clean samples as the
    block's automatic removal (raises ValueError for an unknown or flat channel)."""
    idx = fit_samples(x, max_fit_samples)
    ref = np.asarray(x.data[find_channel(x, ref_channel), idx], np.float64)
    if ref.std() == 0:
        raise ValueError(f'Reference channel "{ref_channel}" is flat.')
    S = np.asarray(sources.data[:, idx], np.float64)
    out = np.zeros(S.shape[0])
    for j in range(S.shape[0]):
        out[j] = np.corrcoef(S[j], ref)[0, 1] if S[j].std() > 0 else 0.0
    return out


@dataclass
class IcaCommonParams:
    """The settings both ICA blocks have (a block adds its own fit settings after these)."""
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


def outputs_for(p) -> dict:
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
    return TableData.from_records(rows, columns=["component", "label", "probability", *classes, "removed"],
                                  ids=["component"])


def rules_table(labels: list[str], measures: list[dict], removed: list[int]) -> TableData:
    """One row per component: class, the measures it was decided on, removed."""
    rows = [{"component": f"IC{j + 1}", "label": lab, **{k: round(float(m[k]), 4) for k in _ic_rules.MEASURES},
             "removed": j + 1 in removed} for j, (lab, m) in enumerate(zip(labels, measures))]
    return TableData.from_records(rows, columns=["component", "label", *_ic_rules.MEASURES, "removed"],
                                  ids=["component"])


def by_size(W: np.ndarray, A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Components of unit-variance sources ordered by size (the norm of the mixing column, largest first), each
    with its largest mixing weight positive."""
    order = np.argsort(-np.linalg.norm(A, axis=0), kind="stable")
    W, A = W[order], A[:, order]
    sign = np.sign(A[np.abs(A).argmax(axis=0), np.arange(A.shape[1])])
    sign[sign == 0] = 1
    return W * sign[:, None], A * sign[None, :]


def _chunks(x, a: int, b: int, chunk: int):
    """(c0, c1, samples c0..c1 of x) of the whole chunks covering a..b, as the whole computation cuts them."""
    for c0 in range(a // chunk * chunk, b, chunk):
        c1 = min(x.shape[1], c0 + chunk)
        yield c0, c1, x.read(None, c0, c1)


def _joined(parts, out_rows):
    y = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)
    return y if out_rows is None else y[np.asarray(out_rows, np.int64)]


def sources_part(x, out_rows, a: int, b: int, rows, W, mean, chunk=CHUNK) -> np.ndarray:
    """Samples a..b of the components — ComputedArray's compute function."""
    parts = []
    for c0, c1, y in _chunks(x, a, b, chunk):
        S = (W @ (np.asarray(y[rows, :], np.float64) - mean[:, None])).astype(np.float32)
        parts.append(S[:, max(a, c0) - c0:min(b, c1) - c0])
    return _joined(parts, out_rows)


def cleaned_part(x, out_rows, a: int, b: int, rows, W, mean, A, sel, chunk=CHUNK) -> np.ndarray:
    """Samples a..b of the signal with the chosen components removed — ComputedArray's compute function."""
    parts = []
    for c0, c1, y in _chunks(x, a, b, chunk):
        S = (W @ (np.asarray(y[rows, :], np.float64) - mean[:, None])).astype(np.float32)
        y[rows, :] -= (A[:, sel] @ S[sel, :]).astype(np.float32)
        parts.append(y[:, max(a, c0) - c0:min(b, c1) - c0])
    return _joined(parts, out_rows)


FITS = ChannelMemo(32 * 1024 ** 2)   # (W, A, mean, warnings) per input signal and fit settings


def run_ica(p, x: SignalData, fit, block_name: str, max_fit_samples: int | None, in_file_ok: bool,
            chunk: int = CHUNK, step_extra: dict | None = None, fit_key: tuple | None = None) -> dict:
    """The whole block: fit(X (n_samples, n_channels), k) -> (unmixing W, mixing A, mean) of unit-variance sources
    ordered by size; then the removal, the outputs and the history step. in_file_ok: a signal still in its file
    keeps its samples there (FastICA); else it is read whole (the memory check allowed it). fit_key: the fit's own
    settings (e.g. ("FastICA", max_iter)); given, the fit is remembered for the same samples learned from (by
    content) and components, so ticking another component to remove does not fit again (the fit is seeded: same result)."""
    rows = good_rows(x)
    if len(rows) < 2:
        raise ValueError("ICA needs at least 2 good (not bad) channels.")
    k = int(p.n_components) or len(rows)
    if k > len(rows):
        warn(f"{k} components requested but only {len(rows)} good channels: using {len(rows)}.")
        k = len(rows)
    idx = fit_samples(x, max_fit_samples)
    if len(idx) < 10 * k:
        raise ValueError(f"Only {len(idx)} clean samples to fit {k} components: use fewer components "
                         "or fewer bad intervals.")
    X = np.asarray(x.data[np.ix_(rows, idx)], np.float64).T
    if np.any(X.std(axis=0) == 0):
        raise ValueError("A good channel is constant (flat): mark it bad before ICA.")
    free = signal_count(x)
    if free < 2:
        raise ValueError("ICA needs at least 2 independent signals: the good channels hold "
                         f"{free} (e.g. 2 channels after re-referencing to their average).")
    if k > free:
        warn(f"The good channels hold only {free} independent signals (one is a sum of the others, e.g. after "
             f"re-referencing to the average): using {free} components instead of {k}.")
        k = free
    if fit_key is None:
        W, A, mean = fit(X, k)
    else:
        def fitted():
            with collect_warnings() as said:   # e.g. "did not converge": said again whenever the fit is reused
                W_, A_, mean_ = fit(X, k)
            return W_, A_, mean_, tuple(said.messages)
        # the samples learned from, by content: whatever changed them (bad intervals, start time, sampling rate, NaN,
        # the file rewritten on disk) gives another key; the fit depends on nothing else
        samples = hashlib.blake2b(np.ascontiguousarray(X.T).data, digest_size=16).hexdigest()   # X.T: no copy
        key = (block_name, *fit_key, k, X.shape, samples)
        W, A, mean, said = FITS.get(x.data, key, fitted)
        for m in said:
            warn(m)

    n = x.n_samples
    in_file = in_file_ok and isinstance(x.data, LazyArray) and p.classify == OFF   # parts computed when read
    if in_file:
        S = ComputedArray(x.data, sources_part, (k, n), {"rows": list(rows), "W": W, "mean": mean, "chunk": chunk},
                          chunk=chunk, name=f"{block_name} sources")
    else:
        S = np.empty((k, n), np.float32)
        for a in range(0, n, chunk):
            S[:, a:a + chunk] = W @ (np.asarray(x.data[rows, a:a + chunk], np.float64) - mean[:, None])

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
            {"rows": list(rows), "W": W, "mean": mean, "A": A, "sel": np.array(remove) - 1, "chunk": chunk},
            chunk=chunk, name=block_name)
    else:
        y = np.array(x.data, dtype=np.float32, copy=True)
    if remove and not in_file:
        sel = np.array(remove) - 1
        for a in range(0, n, chunk):
            y[rows, a:a + chunk] -= (A[:, sel] @ S[sel, a:a + chunk]).astype(np.float32)
    elif not remove and not p.ref_channel.strip() and p.classify == OFF:
        warn("No component selected for removal: 'out' equals the input (look at 'sources' to choose).")

    step = {"op": block_name, **to_dict(p), **(step_extra or {}), "components": k,
            "removed": [f"IC{c}" for c in sorted(remove)], "fit_samples": int(len(idx)),
            "channels_used": [x.channels[r] for r in rows]}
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
