"""Spike sorting settings per channel: which threshold (Spike Detection) and clustering (Spike Clustering)
apply to each channel.

Every channel uses the block's settings for all channels unless it has its own entry:

    thresholds        {"3": {"method", "mode", "high", "low", "high_sd", "low_sd"}, ...}
    cluster_settings  {"3": {"algorithm", "n_clusters", "n_pcs"}, ...}

Threshold method: "µV" (fixed value) or "MAD" (multiple of the channel's noise σ = median(|x|) / 0.6745,
so every channel gets its own µV threshold from its noise level). Both value pairs are kept, so
switching the method back and forth loses nothing.

A saved sorting (a Spikes file on Spike Detection's "sorting" port, or a Clusters file on Spike
Clustering's input) is loaded as entries with method / algorithm "Saved": the channel shows the file as
they are, nothing is recomputed. "orig" keeps the settings the file was made with; editing the
channel turns the entry back into normal settings (orig) and only that channel is computed again.
"""
from __future__ import annotations

import math
import zlib

import numpy as np

from nims.modlib.internal.spike.threshold import BOTH, HIGH, LOW

UV, MAD, SAVED = "µV", "MAD", "Saved"
METHODS = [UV, MAD]
MODES = [LOW, HIGH, BOTH]
ALGORITHMS = ["KMeans", "GMM", "Isosplit"]
DET_KEYS = ("method", "mode", "high", "low", "high_sd", "low_sd")
CLU_KEYS = ("algorithm", "n_clusters", "n_pcs")
# Look of the Spike Clustering window (view settings of the block, see nims/modlib/internal/windows/
# spike_clustering_style.py): one place for the defaults, read by the block's parameters and by the window.
CLUSTER_STYLE_DEFAULTS = {
    "colors": {},            # {"0": "#rrggbb"}, "-1": not clustered; the others come from the palette
    "wave_width": 0.0,       # px, 0 = automatic
    "wave_opacity": 0,       # %, 0 = automatic
    "mean_width": 2.0,       # px
    "mean_color": "",        # "" = dark grey
    "overview_width": 1.5,   # px
    "band_opacity": 27,      # %
    "point_size": 7.0,       # px
}
# where a channel's settings come from
ALL, OWN, FROM_FILE = "all", "own", "saved"


def resolve_channel(x, text: str):
    """Channel id named by `text` (compared as text), or the first channel."""
    text = str(text or "").strip()
    for c in x.channels:
        if str(c) == text:
            return c
    return x.channels[0] if x.channels else None


# detection -------------------------------------------------------------------------
def default_detection(p) -> dict:
    return dict(method=p.method, mode=p.mode, high=p.high, low=p.low, high_sd=p.high_sd, low_sd=p.low_sd)


def channel_detection(p, ch) -> dict:
    """Detection settings of channel `ch` plus "source" (ALL / OWN / FROM_FILE). Saved entries also carry
    "orig" (method the file used) and "sigma" (the noise level the file recorded)."""
    d = default_detection(p)
    own = (p.thresholds or {}).get(str(ch))
    if not own:
        d["source"] = ALL
        return d
    d.update({k: own[k] for k in DET_KEYS + ("orig", "sigma") if k in own})
    d["source"] = FROM_FILE if d["method"] == SAVED else OWN
    return d


def editable(d: dict) -> dict:
    """Plain settings (DET_KEYS) of a channel: a saved entry becomes the method the file used."""
    out = {k: d.get(k) for k in DET_KEYS}
    if out["method"] == SAVED:
        out["method"] = d.get("orig") if d.get("orig") in METHODS else UV
        if out["method"] == UV and (out["high"] is None or out["low"] is None):
            out["high"] = 50.0 if out["high"] is None else out["high"]
            out["low"] = -50.0 if out["low"] is None else out["low"]
    for k, dflt in (("high_sd", 4.5), ("low_sd", -4.5)):
        if out[k] is None:
            out[k] = dflt
    return out


def thresholds_uv(d: dict, sigma: float | None) -> tuple:
    """(high, low) in µV: fixed values, k × σ (MAD; NaN while σ is unknown), or what the file recorded."""
    if d.get("method") == SAVED:
        return _num(d.get("high")), _num(d.get("low"))
    if d.get("method") == MAD:
        s = _num(sigma)
        return d["high_sd"] * s, d["low_sd"] * s
    return float(d["high"]), float(d["low"])


def _num(v) -> float:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return math.nan
    return v


def own_channels(p) -> list[str]:
    return sorted((p.thresholds or {}).keys(), key=_natural)


def _natural(text):
    return (0, int(text)) if str(text).lstrip("-").isdigit() else (1, str(text))


# clustering -------------------------------------------------------------------------
def default_clustering(p) -> dict:
    return dict(algorithm=p.algorithm, n_clusters=p.n_clusters, n_pcs=p.n_pcs)


def channel_clustering(p, ch) -> dict:
    d = default_clustering(p)
    own = (p.cluster_settings or {}).get(str(ch))
    if not own:
        d["source"] = ALL
        return d
    d.update({k: own[k] for k in CLU_KEYS + ("orig",) if k in own})
    d["source"] = FROM_FILE if d["algorithm"] == SAVED else OWN
    return d


def editable_clustering(d: dict) -> dict:
    out = {k: d.get(k) for k in CLU_KEYS}
    if out["algorithm"] == SAVED:
        out["algorithm"] = d.get("orig") if d.get("orig") in ALGORITHMS else ALGORITHMS[0]
    out["n_clusters"] = int(out["n_clusters"] or 3)
    out["n_pcs"] = int(out["n_pcs"] or 2)
    return out


def clustered_channels(p, channels: list) -> list:
    """Channels to cluster: all, or the chosen ones (Run Clustering per channel)."""
    if p.cluster_all:
        return list(channels)
    chosen = {str(c) for c in (p.cluster_channels or [])}
    return [c for c in channels if str(c) in chosen]


# saved sortings ---------------------------------------------------------------------
def sorting_signature(s) -> str:
    """Short content id of a Spikes/Clusters object (same file -> same id, across sessions)."""
    h = zlib.crc32(np.ascontiguousarray(s.peak_index, dtype=np.int64).tobytes())
    ch = np.asarray(s.spike_channel)
    h = zlib.crc32(ch.astype(np.int64).tobytes() if ch.dtype.kind in "iu" else repr(ch.tolist()).encode(), h)
    labels = getattr(s, "labels", None)
    if labels is not None:
        h = zlib.crc32(np.ascontiguousarray(labels, dtype=np.int64).tobytes(), h)
    return f"{s.kind}:{s.n_spikes}:{h:08x}"


def recorded_detection(s, ch) -> dict:
    """What the file says about the detection of channel `ch` (per channel if recorded, else its defaults)."""
    det = s.detection or {}
    rec = dict((det.get("per_channel") or {}).get(str(ch)) or {})
    for k in ("method", "mode", "high", "low", "high_sd", "low_sd"):
        if k not in rec and k in det:
            rec[k] = det[k]
    if rec.get("method") == MAD and "high_uv" not in rec:
        rec["high_uv"] = rec["low_uv"] = None  # σ unknown
    return rec


def saved_entry(s, ch) -> dict:
    """thresholds entry that shows channel `ch` of sorting `s` as it is."""
    rec = recorded_detection(s, ch)
    method = rec.get("method") if rec.get("method") in METHODS else UV
    entry = {"method": SAVED, "orig": method, "mode": rec.get("mode") if rec.get("mode") in MODES else LOW,
             "high": rec.get("high_uv", rec.get("high")), "low": rec.get("low_uv", rec.get("low")),
             "high_sd": rec.get("high_sd"), "low_sd": rec.get("low_sd")}
    if rec.get("sigma") is not None:
        entry["sigma"] = rec["sigma"]
    return {k: _plain(v) for k, v in entry.items()}


def saved_cluster_entry(s, ch) -> dict:
    per = ((s.clustering or {}).get("per_channel") or {}).get(str(ch)) or {}
    algo = per.get("algorithm", s.clustering.get("algorithm"))
    n_k = len(s.cluster_ids(ch))
    n_pcs = int(per.get("n_pcs") or s.clustering.get("n_pcs") or (s.features.shape[1] if s.features.ndim == 2 else 2))
    return {"algorithm": SAVED, "orig": algo if algo in ALGORITHMS else ALGORITHMS[0],
            "n_clusters": int(per.get("n_clusters") or n_k or 3), "n_pcs": max(1, n_pcs)}


def _plain(v):
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def settings_from_sorting(p, s) -> dict:
    """Parameter changes that show sorting `s` exactly as it was saved (each block keeps its own fields)."""
    from nims.api import ClusterData

    det = s.detection or {}
    changes = dict(sorting_id=sorting_signature(s))
    if s.pre + s.post > 0:       # spike times only (no waveforms): the block keeps its own snippet length
        changes.update(pre_ms=round(s.pre / s.fs * 1000, 6), post_ms=round(s.post / s.fs * 1000, 6))
    if det.get("method") in METHODS:
        changes["method"] = det["method"]
    if det.get("mode") in MODES:
        changes["mode"] = det["mode"]
    for k in ("high", "low", "high_sd", "low_sd", "merge_ms"):
        if isinstance(det.get(k), (int, float)) and math.isfinite(det[k]):
            changes[k] = float(det[k])
    bad = set(s.bad_channels)
    changes["thresholds"] = {str(ch): saved_entry(s, ch) for ch in s.channels if ch not in bad}
    clustered = []
    if isinstance(s, ClusterData) and len(s.labels) == s.n_spikes:
        clustered = [ch for ch in s.channels if s.cluster_ids(ch)]
    if clustered:
        c = s.clustering or {}
        if c.get("algorithm") in ALGORITHMS:
            changes["algorithm"] = c["algorithm"]
        for k in ("n_clusters", "n_pcs"):
            if isinstance(c.get(k), (int, float)) and c[k] >= 1:
                changes[k] = int(c[k])
        changes.update(cluster_all=False, cluster_channels=[str(ch) for ch in clustered],
                       cluster_settings={str(ch): saved_cluster_entry(s, ch) for ch in clustered})
    else:
        changes.update(cluster_channels=[], cluster_settings={})
    return changes
