"""Spike sorting computation, channel by channel with per-channel settings: detect_only() is the
Spike Detection block (nims/modules/processor/spike/spike_detection.py); cluster_only() is the Spike Clustering block
(nims/modules/processor/spike/spike_clustering.py), which remembers each channel's clusters by the content of its
waveforms, so a threshold change upstream re-clusters only the channels whose spikes changed.

Each channel is detected with its own threshold (nims/modlib/internal/spike/spike_settings.py) and clustered with
its own settings. Per-channel results are memoized as small arrays (peak indices, labels, PCA scores;
nims/modlib/internal/spike/memo.py), so changing one channel recomputes that channel only, and nothing
large is kept outside the block result cache (whose size the status bar shows).

Channels whose entry is "Saved" take their spikes / clusters from the connected saved file as they are.
That needs the sorting's snippet window (pre / post), merge window and start time to match; when one
of them changed, every channel is detected again from the signal with the settings the file used.

A signal still in its file (LazyArray, large recordings): its channels are read in groups that fit in memory
(channel_groups: one pass over the file per group) and each group is detected exactly as above, so the spikes
are the same as from the whole signal in memory.

Speed: channels are detected on threads (numpy releases the GIL) and clustered in worker processes
(nims/framework/core/workers.py) when there is enough work. The silhouette — by far the costliest metric — is
not computed here unless p.silhouette_all: the window computes it for the channel being looked at.
"""
from __future__ import annotations

import dataclasses
import json
import os
import zlib

import numpy as np

from nims.api import ClusterData, LazyArray, compute_pool as POOL, in_bad_intervals, result_dict, thread_map, warn
from nims.api import MEMORY_FIXES, NotEnoughMemory, format_bytes, usable_memory
from nims.modlib.internal.spike.cluster import cluster_channel
from nims.modlib.internal.spike.detect import (AS_DETECTED, align_peaks, assemble_spikes, channel_peaks, snippets,
                                               window_samples)
from nims.modlib.internal.spike.memo import ChannelMemo, WeakResults
from nims.modlib.internal.spike.silhouette import cluster_silhouettes
from nims.modlib.internal.spike.spike_settings import (MAD, SAVED, channel_clustering, channel_detection,
                                                       clustered_channels, default_clustering, default_detection,
                                                       editable, editable_clustering, own_channels,
                                                       recorded_detection, thresholds_uv)
from nims.modlib.internal.spike.threshold import merge_ticks, noise_sigma

PARALLEL_MIN_SPIKES = 20_000   # less: clustering here is quicker than handing it to the worker processes
MEMO = ChannelMemo()
_RESULTS = WeakResults()


def detect_only(p, x, s):
    """SpikeData of every channel from signal `x` and/or saved sorting `s` (Spike Detection block).
    `p` needs the detection fields only (no clustering settings)."""
    ref = x if x is not None else s
    if ref is None:
        raise ValueError("Connect a continuous signal (or saved spikes) to the block.")
    if not ref.channels:
        raise ValueError("The input has no channels.")
    key = "detect:" + json.dumps(result_dict(p), sort_keys=True, default=str)   # view settings left out
    return _RESULTS.get((x, s), key, lambda: {"spikes": _detect(p, x, s)})["spikes"]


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
    return _cluster(p, spikes, spikes if saved else None, from_file, keys)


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


def _detect(p, x, s):
    """SpikeData of every channel (each with its own threshold, or as saved in `s`)."""
    ref = x if x is not None else s
    if x is not None and s is not None and abs(float(s.fs) - float(x.fs)) > 1e-6 * float(x.fs):
        raise ValueError(f"The sorting was made at {s.fs:g} Hz but the signal is {x.fs:g} Hz.")
    fs = ref.fs
    pre, post = window_samples(fs, p.pre_ms, p.post_ms)
    t0 = float(getattr(x, "t0", 0.0)) if x is not None else float(s.t0)
    saved = _Saved(s, x, pre, post, p.merge_ms) if s is not None else None
    bad = set(ref.bad_channels)
    align = getattr(p, "align", AS_DETECTED)
    not_numbers: dict = {}     # channel -> spikes left out (snippet holding NaN / inf); written by the threads

    def detect(ch, x=x):
        """(peaks, waveforms, detection info) of one channel (`x`: the signal, or the group holding it)."""
        d = channel_detection(p, ch)
        if d["method"] == SAVED and saved is not None and saved.ok and ch in s.channels:
            _, pk, waves = saved.channel(ch)
            return pk, waves, recorded_detection(s, ch)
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
        if align != AS_DETECTED:
            pk = align_peaks(x.data[row], pk, align, round(p.align_ms / 1000 * fs), pre, post)
            if len(pk) and x.bad_intervals:   # a peak moved into a bad interval is left out, like one found there
                pk = pk[~in_bad_intervals(x, getattr(x, "t0", 0.0) + pk / x.fs)]
        waves = snippets(x.data[row], pk, pre, post)
        ok = np.isfinite(waves).all(axis=1) if len(pk) else np.ones(0, bool)
        if not ok.all():   # at / next to samples that are not numbers (-inf crosses a threshold, NaN has no shape)
            not_numbers[ch] = int(len(ok) - np.count_nonzero(ok))
            pk, waves = pk[ok], waves[ok]
        return pk, waves, dict(e, sigma=sigma, high_uv=hi, low_uv=lo)

    chans = [ch for ch in ref.channels if ch not in bad]
    if x is not None and isinstance(x.data, LazyArray):   # still in its file: channel groups that fit
        results = []
        for group in channel_groups(x, chans):
            xg = rows_in_memory(x, group)
            results += thread_map(lambda ch, xg=xg: detect(ch, xg), group)
    else:
        results = thread_map(detect, chans)
    if not_numbers:
        warn(f"Spike Detection: {sum(not_numbers.values())} spike(s) at samples that are not numbers (NaN / inf) "
             f"were left out (channel{'s' if len(not_numbers) > 1 else ''} "
             f"{', '.join(str(c) for c in chans if c in not_numbers)})")
    parts, per_channel = [], {}
    for ch, (pk, waves, info) in zip(chans, results):  # numpy frees the GIL
        parts.append((ch, pk, waves))
        per_channel[str(ch)] = info

    detection = dict(default_detection(p), merge_ms=p.merge_ms, pre_ms=p.pre_ms, post_ms=p.post_ms,
                     channels="all", per_channel=per_channel)
    if align != AS_DETECTED:
        detection.update(align=align, align_ms=p.align_ms)
    if x is not None:
        detection["duration_s"] = round(x.n_samples / x.fs, 6)   # recording length: firing rates downstream
        bad = [[round(float(a) - x.t0, 6), round(float(b) - x.t0, 6)] for a, b in x.bad_intervals]
        if bad:
            detection["bad_s"] = bad          # not searched: rates and presence count the good time only
    elif s is not None and (s.detection or {}).get("duration_s"):
        detection["duration_s"] = s.detection["duration_s"]
        if s.detection.get("bad_s"):
            detection["bad_s"] = s.detection["bad_s"]
    step = dict(default_detection(p), op=p.op_name, merge_ms=p.merge_ms, pre_ms=p.pre_ms, post_ms=p.post_ms,
                channels=detection["channels"])
    if own_channels(p):
        step["own thresholds"] = ", ".join(own_channels(p))
    spikes = assemble_spikes(x if x is not None else s, parts, pre, post, t0, detection,
                             list(ref.history) + [step])
    return spikes


WORK_ROWS = 4   # a detecting thread's work arrays, in channel lengths
MAX_THREADS = 16   # the shared thread pool's size (nims/framework/core/workers.py thread_map)


def group_size(n_samples: int, n_chans: int, room) -> int:
    """Channels per group: the group's samples + the work of the threads detecting it (at most one thread per channel
    of the group, MAX_THREADS in all) fit in `room` bytes (None: every channel at once). 0: not even one fits."""
    row = max(1, n_samples * 4)
    if room is None:
        return max(1, n_chans)
    best = 0
    for g in range(1, n_chans + 1):
        if (g + min(g, MAX_THREADS) * WORK_ROWS) * row > room:
            break
        best = g
    return best


def channel_groups(x, chans: list) -> list[list]:
    """`chans` cut into groups that fit in the memory that may be used now (group_size)."""
    size = group_size(x.n_samples, len(chans), usable_memory())
    if size < 1:
        row = x.n_samples * 4
        raise NotEnoughMemory(f"Spike Detection: one channel ({format_bytes(row)}) and its work "
                              f"({format_bytes((1 + WORK_ROWS) * row)}) do not fit in the memory that may be used now "
                              f"({format_bytes(max(0, usable_memory() or 0))}). " + MEMORY_FIXES)
    return [list(chans[i:i + size]) for i in range(0, len(chans), size)]


def rows_in_memory(x, chans: list):
    """The signal with only these channels, their samples read from the file in one pass."""
    rows = [x.row_of(ch) for ch in chans]
    names = [x.channel_names[r] if r < len(x.channel_names) else "" for r in rows] if x.channel_names else []
    return dataclasses.replace(x, data=x.data.read(rows), channels=list(chans), channel_names=names)


def detection_memory(x) -> int:
    """Bytes Spike Detection needs for signal `x` (a group of channels at a time when it is still in its file)."""
    if x is None:
        return 0
    row = x.n_samples * 4
    if not isinstance(x.data, LazyArray):
        return 3 * x.n_channels * row    # crossings and snippets (many with a low threshold): no signal copy
    return (1 + WORK_ROWS) * row     # at least one channel at a time (more when they fit: channel_groups)


def _cluster(p, spikes, s, from_file: dict, keys: dict) -> ClusterData:
    """Cluster the chosen channels: saved clusters as they are, remembered ones from the memo, the rest
    in parallel worker processes when the work is big enough (nims/framework/core/workers.py)."""
    n = spikes.n_spikes
    chans = [c for c in clustered_channels(p, list(spikes.channels)) if c not in set(spikes.bad_channels)]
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
        if not spikes.has_waveforms:
            raise ValueError(f"Spike Clustering: these spikes have no waveforms (spike times only, e.g. units read "
                             f"from a file) — clustering sorts spikes by their shapes, so channel {ch} can only keep "
                             f"its saved clusters.")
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
            if any(r.get("sil") is None for r in rows) and pcs.ndim == 2 and pcs.shape[1]:
                sil = cluster_silhouettes(pcs, lab)
                done[ch] = (idx, lab, pcs, [dict(r, sil=r["sil"] if r.get("sil") is not None
                                                 else sil.get(int(r["label"]))) for r in rows])

    labels = np.full(n, -1, np.int64)
    width = max([v[2].shape[1] for v in done.values()], default=p.n_pcs)   # 0: kept clusters without PCA scores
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
    fields["history"] = list(spikes.history) + [dict(default_clustering(p), op=p.op_name,
                                                      channels=clustering["channels"])]
    return ClusterData(labels=labels, features=features, metrics=metrics, clustering=clustering, **fields)


def by_amplitude(lab: np.ndarray, rows: list) -> tuple[np.ndarray, list]:
    """Renumber a channel's clusters by peak-to-peak amplitude, largest first: unit 0 is the biggest on every
    channel, so the colours match across channels."""
    order = sorted(rows, key=lambda r: (-(r.get("p2p") or 0.0), r["label"]))
    new = {r["label"]: i for i, r in enumerate(order)}
    table = np.arange(max([int(lab.max()) + 1 if len(lab) else 0] + [r["label"] + 1 for r in rows]))
    for old, n in new.items():
        table[old] = n
    out = np.where(lab >= 0, table[np.clip(lab, 0, None)], lab)
    return out, sorted((dict(r, label=new[r["label"]]) for r in rows), key=lambda r: r["label"])


def cluster_job(work):
    """One channel: (labels by amplitude, PCA scores float32, metric rows without silhouette). Runs in a
    worker process."""
    waves, algorithm, n_clusters, n_pcs = work
    lab, pcs, rows = cluster_channel(waves, algorithm, n_clusters, n_pcs, silhouette=False)
    lab, rows = by_amplitude(lab.astype(np.int64), rows)
    return lab, pcs.astype(np.float32), rows
