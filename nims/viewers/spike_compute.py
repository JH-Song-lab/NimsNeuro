"""Spike Viewer / Spike Detection computation: detection and clustering channel by channel, with
per-channel settings. compute() is the Spike Viewer (detection + clustering); detect_only() is the
Spike Detection block (nims/viewers/spike_detection.py); cluster_only() is the Spike Clustering block
(nims/viewers/spike_clustering.py), which remembers each channel's clusters by the content of its
waveforms, so a threshold change upstream re-clusters only the channels whose spikes changed.

Each channel is detected with its own threshold (nims/viewers/spike_settings.py) and clustered with
its own settings. Per-channel results are memoized as small arrays (peak indices, labels, PCA scores;
nims/analysis/spike/memo.py), so changing one channel recomputes that channel only, and nothing
large is kept outside the block result cache (whose size the status bar shows).

Channels whose entry is "Saved" take their spikes / clusters from the connected sorting as they are.
That needs the sorting's snippet window (pre / post), merge window and start time to match; when one
of them changed, every channel is detected again from the signal with the settings the file used.

Speed: channels are detected on threads (numpy releases the GIL) and clustered in worker processes
(nims/core/workers.py) when there is enough work. The silhouette — by far the costliest metric — is
not computed here unless p.silhouette_all: the window computes it for the channel being looked at.
"""
from __future__ import annotations

import json
import zlib

import numpy as np

from nims.analysis.spike.cluster import cluster_channel
from nims.analysis.spike.detect import assemble_spikes, channel_peaks, snippets, window_samples
from nims.analysis.spike.memo import ChannelMemo, WeakResults
from nims.analysis.spike.silhouette import cluster_silhouettes
from nims.analysis.spike.threshold import merge_ticks, noise_sigma
from nims.core.params import result_dict, to_dict
from nims.core.workers import POOL, thread_map
from nims.data import ClusterData
from nims.data.annotations import in_bad_intervals

from .spike_settings import (MAD, SAVED, channel_clustering, channel_detection, channel_matters,
                             clustered_channels, default_clustering, default_detection, editable,
                             editable_clustering, own_channels, recorded_detection, resolve_channel,
                             thresholds_uv)

OP = "Spike Viewer"
PARALLEL_MIN_SPIKES = 20_000   # less: clustering here is quicker than handing it to the worker processes
MEMO = ChannelMemo()
_RESULTS = WeakResults()


def compute(p, x, s) -> dict:
    """{"spikes": SpikeData[, "clusters": ClusterData]} from signal `x` and/or saved sorting `s`."""
    ref = x if x is not None else s
    if ref is None:
        raise ValueError("Connect a continuous signal (or a saved sorting) to the block.")
    if not ref.channels:
        raise ValueError("The input has no channels.")
    shown = resolve_channel(ref, p.channel)
    key = dict(to_dict(p), channel=str(shown) if channel_matters(p) else None)
    return _RESULTS.get((x, s), json.dumps(key, sort_keys=True, default=str), lambda: _compute(p, x, s, shown))


def detect_only(p, x, s):
    """SpikeData of every channel from signal `x` and/or saved sorting `s` (Spike Detection block).
    `p` needs the detection fields only (no clustering settings)."""
    ref = x if x is not None else s
    if ref is None:
        raise ValueError("Connect a continuous signal (or saved spikes) to the block.")
    if not ref.channels:
        raise ValueError("The input has no channels.")
    key = "detect:" + json.dumps(result_dict(p), sort_keys=True, default=str)   # view settings left out
    return _RESULTS.get((x, s), key, lambda: {"spikes": _detect(p, x, s, ref.channels[0])[0]})["spikes"]


class _Content:
    """Memo owner for results keyed by content (lives as long as the module)."""


_CONTENT = _Content()


def _waves_key(spikes, idx) -> tuple:
    w = np.ascontiguousarray(spikes.waveforms[idx])
    return ("waves", spikes.pre, spikes.post, len(idx), zlib.crc32(w.tobytes()),
            zlib.crc32(np.ascontiguousarray(spikes.peak_index[idx], dtype=np.int64).tobytes()))


def cluster_only(p, spikes):
    """ClusterData of `spikes` (Spike Clustering block). When `spikes` already is ClusterData (a saved
    sorting), channels whose setting is "Saved" keep its labels as they are."""
    if spikes is None:
        raise ValueError("Connect spikes (from Spike Detection, or a saved Spikes / Clusters file).")
    key = "cluster:" + json.dumps(result_dict(p), sort_keys=True, default=str)
    return _RESULTS.get((spikes,), key, lambda: {"clusters": _cluster_spikes(p, spikes)})["clusters"]


def _cluster_spikes(p, spikes) -> ClusterData:
    saved = isinstance(spikes, ClusterData) and len(spikes.labels) == spikes.n_spikes
    keys, from_file = {}, {}
    for ch in spikes.channels:
        idx = np.flatnonzero(spikes.spike_channel == ch)
        if len(idx) < 2:
            continue
        keys[ch] = (_CONTENT, _waves_key(spikes, idx))
        if saved:
            from_file[ch] = idx
    return _cluster(p, spikes, spikes if saved else None, from_file, keys, None)


def _bad_key(obj) -> tuple:
    return tuple(tuple(float(v) for v in iv) for iv in (obj.bad_intervals or []))


def noise_of(x, row: int) -> float:
    """σ of one row (memoized: it does not depend on the threshold)."""
    keep = None
    if x.bad_intervals:
        t0 = getattr(x, "t0", 0.0)
        keep = lambda idx: ~in_bad_intervals(x, t0 + idx / x.fs)  # noqa: E731
    return MEMO.get(x, ("sigma", row, _bad_key(x)), lambda: noise_sigma(x.data[row], keep))


class _Saved:
    """The spikes of a connected sorting, per channel, when they can be reused as they are."""

    def __init__(self, s, x, pre: int, post: int, merge_ms: float):
        self.s, self.x = s, x
        rec_merge = (s.detection or {}).get("merge_ms")
        self.ok = (s is not None and (s.pre, s.post) == (pre, post)
                   and (not isinstance(rec_merge, (int, float)) or abs(rec_merge - merge_ms) < 1e-9)
                   and (x is None or (abs(float(s.t0) - float(getattr(x, "t0", 0.0))) < 0.5 / x.fs
                                      and (s.n_spikes == 0 or int(s.peak_index.max()) + s.post < x.n_samples))))

    def channel(self, ch):
        """(indices into the sorting, peak indices, waveforms) of channel `ch`, minus spikes inside the
        signal's artifact intervals."""
        s, x = self.s, self.x
        idx = np.flatnonzero(s.spike_channel == ch)
        if x is not None and x.bad_intervals and len(idx):
            idx = idx[~in_bad_intervals(x, s.t0 + s.peak_index[idx] / s.fs)]
        return idx, s.peak_index[idx], s.waveforms[idx]


def _compute(p, x, s, shown) -> dict:
    spikes, from_file, keys = _detect(p, x, s, shown)
    out = {"spikes": spikes}
    if p.clustering:
        out["clusters"] = _cluster(p, spikes, s, from_file, keys, shown)
    return out


def _detect(p, x, s, shown):
    """(SpikeData, {channel: indices into the sorting}, {channel: (memo source, key)}) of the target channels."""
    ref = x if x is not None else s
    if x is not None and s is not None and abs(float(s.fs) - float(x.fs)) > 1e-6 * float(x.fs):
        raise ValueError(f"The sorting was made at {s.fs:g} Hz but the signal is {x.fs:g} Hz.")
    fs = ref.fs
    pre, post = window_samples(fs, p.pre_ms, p.post_ms)
    t0 = float(getattr(x, "t0", 0.0)) if x is not None else float(s.t0)
    saved = _Saved(s, x, pre, post, p.merge_ms) if s is not None else None
    bad = set(ref.bad_channels)
    all_channels = getattr(p, "all_channels", True)
    targets = list(ref.channels) if all_channels else [shown]

    def detect(ch):
        """(peaks, waveforms, memo source + key of the channel's spikes, info, indices into the sorting)."""
        d = channel_detection(p, ch)
        if d["method"] == SAVED and saved is not None and saved.ok and ch in s.channels:
            idx, pk, waves = saved.channel(ch)
            key = (s, ("saved", str(ch), _bad_key(x) if x is not None else ()))
            return pk, waves, key, recorded_detection(s, ch), idx
        if x is None:
            raise ValueError(f"Channel {ch}: its settings differ from the saved sorting. Connect the recording "
                             f"to the block's 'in' port to detect it again.")
        e = editable(d)
        row = x.row_of(ch)
        sigma = noise_of(x, row) if e["method"] == MAD else None
        hi, lo = thresholds_uv(e, sigma)
        merge = merge_ticks(e["mode"], pre, post, p.merge_ms / 1000, fs)
        dkey = ("peaks", row, e["mode"], hi, lo, pre, post, merge, _bad_key(x))
        pk = MEMO.get(x, dkey, lambda: channel_peaks(x, row, e["mode"], hi, lo, pre, post, merge))
        return pk, snippets(x.data[row], pk, pre, post), (x, dkey), dict(e, sigma=sigma, high_uv=hi, low_uv=lo), None

    chans = [ch for ch in targets if ch not in bad]
    parts, per_channel = [], {}
    keys: dict = {}          # channel -> (memo source, key of its spikes)
    from_file: dict = {}     # channel -> indices into the sorting (spikes reused as they are)
    for ch, (pk, waves, key, info, idx) in zip(chans, thread_map(detect, chans)):  # numpy frees the GIL
        parts.append((ch, pk, waves))
        per_channel[str(ch)] = info
        keys[ch] = key
        if idx is not None:
            from_file[ch] = idx

    detection = dict(default_detection(p), merge_ms=p.merge_ms, pre_ms=p.pre_ms, post_ms=p.post_ms,
                     channels="all" if all_channels else str(shown), per_channel=per_channel)
    if x is not None:
        detection["duration_s"] = round(x.n_samples / x.fs, 6)   # recording length: firing rates downstream
    elif s is not None and (s.detection or {}).get("duration_s"):
        detection["duration_s"] = s.detection["duration_s"]
    step = dict(default_detection(p), op=getattr(p, "op_name", OP), merge_ms=p.merge_ms, pre_ms=p.pre_ms, post_ms=p.post_ms,
                channels=detection["channels"])
    if own_channels(p):
        step["own thresholds"] = ", ".join(own_channels(p))
    spikes = assemble_spikes(x if x is not None else s, parts, pre, post, t0, detection,
                             list(ref.history) + [step])
    return spikes, from_file, keys


def _cluster(p, spikes, s, from_file: dict, keys: dict, shown) -> ClusterData:
    """Cluster the chosen channels: saved clusters as they are, remembered ones from the memo, the rest
    in parallel worker processes when the work is big enough (nims/core/workers.py)."""
    n = spikes.n_spikes
    chans = [c for c in clustered_channels(p, list(spikes.channels), shown) if c not in set(spikes.bad_channels)]
    done: dict = {}       # channel -> (spike indices, labels, PCA scores, metric rows)
    per: dict = {}        # channel -> settings used
    jobs = []             # (channel, spike indices, memo source, memo key, settings)
    for ch in chans:
        idx = np.flatnonzero(spikes.spike_channel == ch)
        if len(idx) < 2:
            continue
        c = channel_clustering(p, ch)
        if c["algorithm"] == SAVED and ch in from_file and isinstance(s, ClusterData) and len(s.labels) == s.n_spikes:
            src = from_file[ch]
            lab = s.labels[src]
            if len(lab) == len(idx) and (lab >= 0).any():
                pcs = (s.features[src] if s.features.ndim == 2 and len(s.features) == s.n_spikes
                       else np.zeros((len(src), 0), np.float32))
                rows = [{k: v for k, v in r.items() if k != "channel"} for r in s.metrics if r.get("channel") == ch]
                done[ch] = (idx, lab, pcs, rows)
                per[str(ch)] = {k: c[k] for k in ("n_clusters", "n_pcs")} | {"algorithm": c.get("orig")}
                continue
        e = editable_clustering(c)
        per[str(ch)] = e
        source, dkey = keys[ch]
        ckey = ("cluster",) + dkey + (e["algorithm"], e["n_clusters"], e["n_pcs"])
        hit = MEMO.peek(source, ckey)
        if hit is not None:
            done[ch] = (idx,) + hit
        else:
            jobs.append((ch, idx, source, ckey, e))

    if jobs:
        work = [(spikes.waveforms[idx], e["algorithm"], e["n_clusters"], e["n_pcs"]) for _, idx, _, _, e in jobs]
        big = len(jobs) > 1 and sum(len(j[1]) for j in jobs) >= PARALLEL_MIN_SPIKES
        results = POOL.map(cluster_job, work) if big else [cluster_job(w) for w in work]
        for (ch, idx, source, ckey, _), res in zip(jobs, results):
            MEMO.put(source, ckey, res)
            done[ch] = (idx,) + res

    if p.silhouette_all:  # exact silhouettes into the output (numba: every core, a fraction of a second)
        for ch, (idx, lab, pcs, rows) in list(done.items()):
            if any(r.get("sil") is None for r in rows):
                sil = cluster_silhouettes(pcs, lab)
                done[ch] = (idx, lab, pcs, [dict(r, sil=r["sil"] if r.get("sil") is not None
                                                 else sil.get(int(r["label"]))) for r in rows])

    labels = np.full(n, -1, np.int64)
    width = max([v[2].shape[1] for v in done.values()], default=p.n_pcs) or p.n_pcs
    features = np.zeros((n, width), np.float32)
    metrics = []
    for ch in chans:
        if ch not in done:
            continue
        idx, lab, pcs, rows = done[ch]
        labels[idx] = lab
        features[idx, :pcs.shape[1]] = pcs
        metrics.extend(dict(r, channel=ch) for r in rows)
    clustering = dict(default_clustering(p), channels="all" if p.cluster_all else ", ".join(str(c) for c in chans),
                      per_channel=per)
    fields = spikes.spike_fields()
    fields["history"] = list(spikes.history) + [dict(default_clustering(p), op=getattr(p, "op_name", OP),
                                                      channels=clustering["channels"])]
    return ClusterData(labels=labels, features=features, metrics=metrics, clustering=clustering, **fields)


def cluster_job(work):
    """One channel: (labels, PCA scores float32, metric rows without silhouette). Runs in a worker process."""
    waves, algorithm, n_clusters, n_pcs = work
    lab, pcs, rows = cluster_channel(waves, algorithm, n_clusters, n_pcs, silhouette=False)
    return lab.astype(np.int64), pcs.astype(np.float32), rows


def warm_up():
    """Import the clustering libraries once in a worker (POOL.warm), so the first Run Clustering is quick."""
    cluster_job((np.random.default_rng(0).normal(size=(20, 8)).astype(np.float32), "KMeans", 2, 2))
