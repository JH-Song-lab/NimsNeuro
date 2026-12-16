"""Block: Template realign — after sorting, place every spike of a unit where its whole waveform matches the unit's
template (mean waveform) best, instead of on the single extreme sample the detector chose
(nims/modlib/internal/spike/template_realign.py).

Why: aligning on the negative / positive peak sample picks that sample *because* it is the most extreme, noise
included — the waveforms of one neuron are jittered against each other, pinched at the peak, and their mean is
too tall and sharp there. With the units known, the template's whole shape gives a steadier reference.

Inputs: clusters (Spike Clustering, or Spike Curation — the usual place is after curation, just before the
analysis blocks: labels, merges and deletions are kept) and signal (the recording Spike Detection got, e.g. after
the band-pass filter: the waveforms are cut from it again).

  * Search up to ± `Shift up to` ms from where each spike was detected; `Rounds` = template → align → template …
    (stops early when nothing moves).
  * Spikes whose best correlation with their unit's template stays under `Least correlation` are not moved.
  * `Reference point`: after aligning, each unit is moved as a whole so that its template's trough, peak, or the
    larger of the two sits at time 0 again (the detector's convention; the times stay comparable with before).
  * Two spikes of a channel that end up within `Same event within` ms were one event detected twice: the one that
    matches its template less well is dropped.
  * Unclustered spikes (cluster −1) and spikes too close to the ends of the recording are left as they are.
Afterwards the waveforms are cut again, the PCA features are computed again per channel, and the unit metrics
(peak to peak, isolation, L-ratio, rate, ISI violations, SNR, presence, amplitude cutoff, d′) are recomputed;
curation labels (good / MUA / noise) and unit numbers stay. Spike Curation's own Re-detect is not changed by this
block (it keeps the classic peak alignment).

Double-click the block: its settings next to one unit's waveforms before and after, their templates, and how far
its spikes moved.

Outputs: clusters (realigned), and table — one row per unit: unit, channel, cluster, unit_label, spikes, moved,
moved_pct, mean_shift_ms, mean_abs_shift_ms, max_abs_shift_ms, unit_offset_ms, low_corr, corr_before,
corr_after, doubles_removed.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np

from nims.api import signal_bytes
from nims.api import ClusterData, SignalData, TableData, attach_plot, param, processor, to_dict, warn
from nims.modlib.internal.spike.curation import (UNSORTED, _cluster_rows, channel_index, duration_s,
                                                 incoming_groups, unit_metrics)
from nims.modlib.internal.spike.realign import source_row
from nims.modlib.internal.spike.template_realign import (LARGER, REFERENCES, cut, drop_doubles, fits, pca_fast,
                                                         realign_unit)
from nims.modlib.internal.spike.unit_quality import d_prime

BLOCK_NAME = "Template realign"
SHOWN = 150            # waveforms per unit kept for the window (before and after)


@dataclass
class TemplateRealignParams:
    max_shift_ms: float = param(0.5, label="Shift up to (ms)", min=0.0, decimals=3,
                                help="A spike moves at most this far from where it was detected")
    iterations: int = param(3, label="Rounds", min=1, max=20,
                            help="Template → align → template again …; stops early when nothing moves")
    min_corr: float = param(0.7, label="Least correlation", min=-1.0, max=1.0, decimals=2,
                            help="Spikes matching their unit's template less than this are not moved")
    reference: str = param(LARGER, label="Reference point", choices=REFERENCES,
                           help="Each unit is then moved as a whole so this point of its template is at time 0")
    double_ms: float = param(0.2, label="Same event within (ms)", min=0.0, decimals=3,
                             help="Two spikes of a channel this close after moving: one event, the worse match goes")


@dataclass
class RealignView:
    """What the window draws (attached to the output table): one entry per unit."""
    units: list
    labels: list
    t_ms: np.ndarray
    before: list = field(default_factory=list)     # (n ≤ SHOWN, samples) waveforms as they came
    after: list = field(default_factory=list)      # the same spikes cut where they are now
    templates_before: list = field(default_factory=list)
    templates_after: list = field(default_factory=list)
    shifts_ms: list = field(default_factory=list)  # every spike's total move
    texts: list = field(default_factory=list)


def describe(p: TemplateRealignParams) -> list[tuple[str, str]]:
    return [("shift", f"± {p.max_shift_ms:g} ms, {p.iterations} rounds"), ("reference", p.reference.split(" (")[0])]


def _ms(samples, fs):
    return float(samples) / fs * 1000.0


def memory(p: TemplateRealignParams, inputs) -> int:
    """Bytes needed: snippets of the units' spikes (float64) and a copy of the signal part they need."""
    sig, cl = inputs.get("signal"), inputs.get("clusters")
    return int(1.5 * signal_bytes(sig)) + 4 * int(getattr(getattr(cl, "waveforms", None), "nbytes", 0))


@processor(BLOCK_NAME, inputs={"clusters": ClusterData, "signal": SignalData},
           outputs={"clusters": ClusterData, "table": TableData}, params=TemplateRealignParams,
           window=BLOCK_NAME, describe=describe, memory=memory)
def template_realign(p: TemplateRealignParams, **inputs) -> dict:
    """Align each unit's spikes to the unit's template (whole-waveform correlation) instead of the peak sample."""
    c = inputs.get("clusters")
    x = inputs.get("signal")
    if not isinstance(c, ClusterData) or len(c.labels) != c.n_spikes:
        raise ValueError(f"{BLOCK_NAME}: connect clusters (Spike Clustering or Spike Curation).")
    if not isinstance(x, SignalData):
        raise ValueError(f"{BLOCK_NAME}: connect the signal Spike Detection got (e.g. after the band-pass filter): "
                         f"the waveforms are cut from it again.")
    if c.n_spikes == 0:
        raise ValueError(f"{BLOCK_NAME}: the clusters have no spikes.")
    if not c.has_waveforms:
        raise ValueError(f"{BLOCK_NAME}: these spikes have no waveforms (spike times only, e.g. a units table read "
                         f"from a file) — the templates are made from the waveforms.")
    fs, pre, post = float(c.fs), int(c.pre), int(c.post)
    max_shift = int(round(p.max_shift_ms / 1000.0 * fs))
    tol = int(round(p.double_ms / 1000.0 * fs))
    labels = c.labels.astype(np.int64)
    peaks = c.peak_index.astype(np.int64).copy()
    waves = np.array(c.waveforms, np.float32, copy=True)
    score = np.full(c.n_spikes, np.nan)
    drop = np.zeros(c.n_spikes, bool)
    infos, missing = {}, []
    channels = [ch for ch in c.channels if len(channel_index(c, ch))]
    for ch in channels:
        idx = channel_index(c, ch)
        row_i = source_row(x, c, ch, idx)
        if row_i is None:
            missing.append(str(ch))
            continue
        row = np.asarray(x.data[row_i], np.float64)
        for k in sorted(set(labels[idx].tolist()) - {-1}):
            sub = idx[labels[idx] == k]
            new, info, sc = realign_unit(row, peaks[sub], pre, post, max_shift, p.iterations, p.min_corr, p.reference)
            info.label = int(k)
            peaks[sub], score[sub] = new, sc
            infos[(ch, int(k))] = (info, sub)
        if tol > 0:
            drop[idx] = drop_doubles(peaks[idx], np.where(labels[idx] >= 0, score[idx], -np.inf), tol)
        ok = idx[fits(peaks[idx], len(row), pre, post, 0)]
        waves[ok] = cut(row, peaks[ok], pre, post).astype(np.float32)
    if missing:
        raise ValueError(f"{BLOCK_NAME}: the signal is not the one the spikes of channel(s) {', '.join(missing[:10])} "
                         f"were cut from — connect the signal Spike Detection got (same filter, same start).")
    # features again per channel (on the realigned waveforms), then the unit metrics
    per = (c.clustering or {}).get("per_channel") or {}
    width = c.features.shape[1] if c.features.ndim == 2 and len(c.features) == c.n_spikes else 2
    feats = np.zeros((c.n_spikes, width))
    keep = ~drop
    for ch in channels:
        idx = channel_index(c, ch)
        idx = idx[keep[idx]]
        n_pcs = int((per.get(str(ch)) or {}).get("n_pcs") or (c.clustering or {}).get("n_pcs") or 2)
        if len(idx) >= 2:
            feats[idx, :min(n_pcs, width)] = pca_fast(waves[idx], n_pcs)[:, :width]
    cur = dataclasses.replace(c, peak_index=peaks, waveforms=waves, features=feats)
    refractory = float(((c.clustering or {}).get("curation") or {}).get("refractory_ms") or 1.5)
    dur = duration_s(c)
    groups = incoming_groups(c)
    metrics = []
    for ch in channels:
        n_pcs = int((per.get(str(ch)) or {}).get("n_pcs") or (c.clustering or {}).get("n_pcs") or 2)
        rows = _cluster_rows(cur, labels, keep, ch, min(n_pcs, width))
        idx = channel_index(cur, ch)
        idx = idx[keep[idx]]
        clustered = idx[labels[idx] >= 0]
        f = feats[clustered][:, :min(n_pcs, width)]
        for r in rows:
            unit = idx[labels[idx] == r["label"]]
            r.update(unit_metrics(cur, unit, pre, refractory, dur))
            dp = d_prime(f, labels[clustered], r["label"]) if len(clustered) else None
            r["d_prime"] = None if dp is None else round(dp, 2)
            r["group"] = groups.get(str(ch), {}).get(str(r["label"]), UNSORTED)
            r["sil"] = None                       # the silhouette is computed again where it is shown
            metrics.append(dict(r, channel=ch))
    n_drop = int(drop.sum())
    moved = int(sum(int((info.shifts != 0).sum()) for info, _ in infos.values()))
    record = dict(op=BLOCK_NAME, **to_dict(p), units=len(infos), spikes_moved=moved, doubles_removed=n_drop)
    fields = cur.spike_fields()
    for k in ("waveforms", "spike_channel", "peak_index"):
        fields[k] = fields[k][keep]
    fields["history"] = list(c.history) + [record]
    clustering = dict(c.clustering or {}, realign=record)
    out = ClusterData(labels=labels[keep], features=feats[keep], metrics=metrics, clustering=clustering, **fields)
    # the table and the window
    cols = {k: [] for k in ("unit", "channel", "cluster", "unit_label", "spikes", "moved", "moved_pct", "mean_shift_ms",
                            "mean_abs_shift_ms", "max_abs_shift_ms", "unit_offset_ms", "low_corr", "corr_before",
                            "corr_after", "doubles_removed")}
    view = RealignView(units=[], labels=[], t_ms=c.waveform_time() * 1000.0)
    rng = np.random.default_rng(0)
    for (ch, k), (info, sub) in infos.items():
        s = info.shifts
        nmov = int((s != 0).sum())
        name = f"{ch}/{k}"
        lab = groups.get(str(ch), {}).get(str(k), UNSORTED)
        cols["unit"].append(name)
        cols["channel"].append(ch)
        cols["cluster"].append(k)
        cols["unit_label"].append(lab)
        cols["spikes"].append(info.spikes)
        cols["moved"].append(nmov)
        cols["moved_pct"].append(round(100.0 * nmov / info.spikes, 2) if info.spikes else np.nan)
        cols["mean_shift_ms"].append(round(_ms(s.mean(), fs), 4) if len(s) else np.nan)
        cols["mean_abs_shift_ms"].append(round(_ms(np.abs(s).mean(), fs), 4) if len(s) else np.nan)
        cols["max_abs_shift_ms"].append(round(_ms(np.abs(s).max(), fs), 4) if len(s) else np.nan)
        cols["unit_offset_ms"].append(round(_ms(info.offset, fs), 4))
        cols["low_corr"].append(info.low_corr)
        cols["corr_before"].append(round(info.corr_before, 4) if np.isfinite(info.corr_before) else np.nan)
        cols["corr_after"].append(round(info.corr_after, 4) if np.isfinite(info.corr_after) else np.nan)
        cols["doubles_removed"].append(int(drop[sub].sum()))
        pick = np.sort(rng.choice(len(sub), min(SHOWN, len(sub)), replace=False)) if len(sub) else np.zeros(0, int)
        view.units.append(name)
        view.labels.append(lab)
        view.before.append(np.asarray(c.waveforms[sub[pick]], np.float32))
        view.after.append(waves[sub[pick]])
        view.templates_before.append(np.asarray(c.waveforms[sub], np.float64).mean(axis=0))
        view.templates_after.append(np.asarray(waves[sub[keep[sub]]], np.float64).mean(axis=0) if keep[sub].any()
                                    else np.zeros(pre + post))
        view.shifts_ms.append(s / fs * 1000.0)
        view.texts.append(f"{name}{f' ({lab})' if lab != UNSORTED else ''}: {nmov} of {info.spikes} spikes moved "
                          f"(mean |shift| {cols['mean_abs_shift_ms'][-1]:.3f} ms, unit offset "
                          f"{cols['unit_offset_ms'][-1]:+.3f} ms) · correlation with the template "
                          f"{info.corr_before:.3f} → {info.corr_after:.3f}"
                          + (f" · {info.low_corr} left (poor match)" if info.low_corr else "")
                          + (f" · {cols['doubles_removed'][-1]} double(s) removed" if cols['doubles_removed'][-1] else ""))
    if n_drop:
        warn(f"{BLOCK_NAME}: {n_drop} spike(s) landed on another spike of their channel (one event detected twice) "
             f"and were removed")
    table = TableData.from_columns(cols, ids=["unit"], info=["channel", "cluster", "unit_label"],
                                   source=dict(c.source, name=BLOCK_NAME), history=list(c.history) + [record])
    return {"clusters": out, "table": attach_plot(table, view)}
