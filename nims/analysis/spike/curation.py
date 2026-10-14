"""Analysis: manual curation of clustered spikes — the human check after automatic sorting.

Every change is an entry in an ordered edit list (kept in the block parameters, so it is saved with the
workspace, shown in the window and can be removed one by one):

    {"op": "delete", "ch": "3", "peaks": [12034, ...]}        wrong detections: removed from the output
    {"op": "move",   "ch": "3", "peaks": [...], "to": 2}       misassigned spikes: to another (or a new) cluster
    {"op": "merge",  "ch": "3", "clusters": [1, 2]}            one unit split in two: keeps the lowest number
    {"op": "split",  "ch": "3", "cluster": 1, "n": 2}          two units in one: KMeans on that cluster's PCA
                                                               (deterministic); the parts get new numbers
Spikes are named by channel + peak sample, so edits survive a re-run of the same pipeline.
Unit labels: groups = {"3": {"0": "good", "1": "mua", "2": "noise"}} (unlisted = "unsorted").

`based_on` remembers each edited channel's input (signature of its spikes and clusters). When the input of a
channel changes (e.g. its threshold upstream), its moves / merges / splits / labels no longer refer to the
same clusters: they are skipped with a warning (deletions still apply) until the input is back or the edits
are removed.

Per unit the output metrics add: group, firing rate (Hz), ISI violations (% of intervals shorter than the
refractory period), SNR (|template peak| / noise σ from the snippets' baseline) next to the clustering's
isolation distance / L-ratio / silhouette.
"""
from __future__ import annotations

import zlib

import numpy as np

from nims.data import ClusterData

from .cluster import cluster_labels
from .pca import pca_scores
from .quality import isolation_distance, l_ratio

GROUPS = ("good", "mua", "noise")
UNSORTED = "unsorted"
OP = "Spike Curation"


def channel_index(c, ch) -> np.ndarray:
    return np.flatnonzero(c.spike_channel == ch)


def channel_signature(c, ch) -> str:
    """Content id of a channel's input spikes and clusters (detects upstream changes)."""
    idx = channel_index(c, ch)
    h = zlib.crc32(np.ascontiguousarray(c.peak_index[idx], dtype=np.int64).tobytes())
    if isinstance(c, ClusterData) and len(c.labels) == c.n_spikes:
        h = zlib.crc32(np.ascontiguousarray(c.labels[idx], dtype=np.int64).tobytes(), h)
    return f"{len(idx)}:{h:08x}"


def _find(c, idx: np.ndarray, peaks) -> np.ndarray:
    """Global spike indices (of this channel's `idx`) whose peak sample is in `peaks`."""
    if len(idx) == 0 or not len(peaks):
        return np.zeros(0, np.int64)
    return idx[np.isin(c.peak_index[idx], np.asarray(peaks, dtype=np.int64))]


def duration_s(c) -> float:
    d = (c.detection or {}).get("duration_s")
    if d:
        return float(d)
    if c.n_spikes == 0:
        return 0.0
    return float(c.peak_index.max() - min(0, c.peak_index.min())) / c.fs


def snippet_noise(waves: np.ndarray, pre: int) -> float:
    """Noise σ from the start of the snippets (before the spike): median(|x|) / 0.6745."""
    base = waves[:, : max(1, pre // 2)]
    return float(np.median(np.abs(base - np.median(base)))) / 0.6745 if base.size else float("nan")


def unit_metrics(c, idx: np.ndarray, pre: int, refractory_ms: float, dur: float) -> dict:
    """Firing rate, ISI violations and SNR of one unit's spikes (global indices `idx`)."""
    n = len(idx)
    out = {"rate_hz": round(n / dur, 3) if dur > 0 else None, "isi_viol": None, "snr": None}
    if n >= 2:
        t = np.sort(c.peak_index[idx]) / c.fs
        isi = np.diff(t)
        out["isi_viol"] = round(100.0 * float((isi < refractory_ms / 1000.0).sum()) / len(isi), 2)
    if n:
        waves = c.waveforms[idx]
        mean = waves.mean(axis=0)
        sigma = snippet_noise(waves, pre)
        peak = float(np.max(np.abs(mean)))
        out["snr"] = round(peak / sigma, 2) if sigma > 0 else None
    return out


def _cluster_rows(c, labels, keep, ch, n_pcs: int) -> list[dict]:
    """Quality rows of one channel after editing (isolation distance / L-ratio on the PCA scores)."""
    idx = channel_index(c, ch)
    idx = idx[keep[idx] & (labels[idx] >= 0)]
    if len(idx) == 0:
        return []
    lab = labels[idx]
    feats = c.features[idx][:, :n_pcs] if c.features.ndim == 2 and len(c.features) == c.n_spikes else \
        np.zeros((len(idx), 0))
    rows = []
    for k in sorted(set(lab.tolist())):
        m = lab == k
        mean = c.waveforms[idx[m]].mean(axis=0)
        iso = isolation_distance(feats, lab, k) if feats.shape[1] else float("nan")
        lr = l_ratio(feats, lab, k) if feats.shape[1] else float("nan")
        rows.append(dict(label=int(k), n=int(m.sum()), p2p=round(float(mean.max() - mean.min()), 2),
                         iso=iso, lratio=lr, sil=None))
    return rows


def apply_curation(c: ClusterData, edits: list, groups: dict, based_on: dict,
                   refractory_ms: float = 1.5, warn=None) -> ClusterData:
    """The curated ClusterData (see the module docstring). `warn(text)` reports skipped edits."""
    if not isinstance(c, ClusterData) or len(c.labels) != c.n_spikes:
        raise ValueError("Spike Curation needs clustered spikes (connect Spike Clustering's 'clusters').")
    labels = c.labels.astype(np.int64).copy()
    keep = np.ones(c.n_spikes, bool)
    by_name = {str(ch): ch for ch in c.channels}
    stale = {name for name, sig in (based_on or {}).items()
             if name in by_name and sig != channel_signature(c, by_name[name])}
    edited, counts = set(), {"delete": 0, "move": 0, "merge": 0, "split": 0}
    skipped = 0
    for e in edits or []:
        name = str(e.get("ch"))
        ch = by_name.get(name)
        if ch is None:
            skipped += 1
            continue
        op = e.get("op")
        idx = channel_index(c, ch)
        if op == "delete":
            hit = _find(c, idx, e.get("peaks", []))
            keep[hit] = False
            counts["delete"] += int(len(hit))
            edited.add(ch)
            continue
        if name in stale:
            skipped += 1
            continue
        if op == "move":
            hit = _find(c, idx, e.get("peaks", []))
            labels[hit] = int(e["to"])
            counts["move"] += int(len(hit))
        elif op == "merge":
            ks = [int(k) for k in e.get("clusters", [])]
            if len(ks) >= 2:
                sel = idx[np.isin(labels[idx], ks)]
                labels[sel] = min(ks)
                counts["merge"] += 1
        elif op == "split":
            k, n = int(e["cluster"]), max(2, int(e.get("n", 2)))
            sel = idx[(labels[idx] == k) & keep[idx]]
            if len(sel) >= n:
                n_pcs = max(1, min(3, c.waveforms.shape[1]))
                sub = cluster_labels(pca_scores(c.waveforms[sel].astype(np.float64), n_pcs), "KMeans", n)
                top = int(labels[idx].max())
                labels[sel] = np.where(sub == 0, k, top + sub)
                counts["split"] += 1
        else:
            skipped += 1
            continue
        edited.add(ch)
    if (stale or skipped) and warn is not None:
        if stale:
            warn(f"Spike Curation: the input of channel(s) {', '.join(sorted(stale))} changed since they were "
                 f"curated — their moves / merges / splits / labels are not applied (deletions are). Put the "
                 f"upstream settings back, or remove those edits.")
        elif skipped:
            warn(f"Spike Curation: {skipped} edit(s) could not be applied.")

    # quality rows: recomputed for edited channels, kept for the others; unit metrics for every unit
    per = (c.clustering or {}).get("per_channel") or {}
    dur = duration_s(c)
    old_rows = {}
    for r in c.metrics:
        old_rows.setdefault(r.get("channel"), []).append(r)
    metrics = []
    for ch in c.channels:
        if ch in edited:
            n_pcs = int((per.get(str(ch)) or {}).get("n_pcs") or c.clustering.get("n_pcs") or 2)
            rows = _cluster_rows(c, labels, keep, ch, n_pcs)
        else:
            rows = [{k: v for k, v in r.items() if k != "channel"} for r in old_rows.get(ch, [])]
        g = {} if str(ch) in stale else (groups or {}).get(str(ch), {})
        idx = channel_index(c, ch)
        idx = idx[keep[idx]]
        for r in rows:
            unit = idx[labels[idx] == r["label"]]
            r.update(unit_metrics(c, unit, c.pre, refractory_ms, dur))
            r["group"] = g.get(str(r["label"]), UNSORTED)
            metrics.append(dict(r, channel=ch))

    record = dict(edits=len(edits or []), deleted=counts["delete"], moved=counts["move"], merges=counts["merge"],
                  splits=counts["split"], refractory_ms=refractory_ms,
                  groups={g: sum(1 for r in metrics if r["group"] == g) for g in GROUPS},
                  skipped_channels=sorted(stale))
    fields = c.spike_fields()
    for k in ("waveforms", "spike_channel", "peak_index"):
        fields[k] = fields[k][keep]
    fields["history"] = list(c.history) + [dict(op=OP, **record)]
    clustering = dict(c.clustering or {}, curation=record)
    feats = c.features[keep] if len(c.features) == c.n_spikes else c.features
    return ClusterData(labels=labels[keep], features=feats, metrics=metrics, clustering=clustering, **fields)
