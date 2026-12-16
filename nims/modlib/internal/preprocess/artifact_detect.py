"""Automatic artifact detection of the "Artifact rejection" block (nims/modules/processor/preprocess/artifact_rejection.py;
private module: not a block). Artifacts are only MARKED (the data is never cut).

Detectors (each can be switched off):
  * Amplitude: |x| above an absolute µV threshold and/or |x - median| above k x robust std
    (1.4826 x MAD) of the channel.
  * Jump: |x[i+1] - x[i]| above k x robust std of the first difference (steps, pops).
  * Flat line: std below a tiny threshold over a sliding window (half-window hop), e.g. a
    disconnected or saturated channel.

Every detection is widened by `padding` on both sides and detections closer than `min gap`
are merged. A checked channel whose marked time exceeds `bad channel fraction` becomes a bad
channel instead of producing time intervals. With scope "Any channel", the remaining
channels' intervals are joined into bad_intervals (absolute seconds, for all channels);
with scope "Per channel" only bad channels are produced.

Channels already marked bad upstream are skipped (unless upstream marks are replaced), and the
robust statistics are estimated from data outside existing bad intervals. Work is done in chunks
and the statistics on a subsample, so long multichannel recordings stay fast.
auto_marks() returns the marks and a short report; see nims/framework/datatype/annotations.py for the marks.
"""
from __future__ import annotations

import numpy as np

from nims.api import NOT_NUMBERS, SignalData, good_mask, nonfinite_samples, warn
from nims.modlib.internal.channels.select import select_rows

SCOPE_ANY = "Any channel marks all channels (time intervals)"
SCOPE_CHANNEL = "Per channel: mark bad channels"
MAD_TO_STD = 1.4826
CHUNK_ELEMENTS = 1 << 22        # samples x channels processed at once (~16 MB of float32)
STATS_BLOCKS, STATS_BLOCK_LEN = 100, 2000   # subsample used for the robust statistics
WARN_FRACTION = 0.30


# --- interval helpers (sample indices, [start, end) ) -------------------------------------
def merge_runs(starts: np.ndarray, ends: np.ndarray, gap: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Merge [start, end) runs that overlap or are at most `gap` samples apart (vectorized)."""
    if len(starts) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    order = np.argsort(starts, kind="stable")
    s, e = starts[order], ends[order]
    reach = np.maximum.accumulate(e)
    new = np.ones(len(s), bool)
    new[1:] = s[1:] > reach[:-1] + gap
    idx = np.flatnonzero(new)
    return s[idx], np.maximum.reduceat(e, idx)


def _runs(flags: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(row, start, end) of every True run of a 2-D bool array, row-major order."""
    d = np.diff(flags.view(np.int8), axis=1, prepend=np.int8(0), append=np.int8(0))
    r0, c0 = np.nonzero(d == 1)
    _, c1 = np.nonzero(d == -1)
    return r0, c0, c1


# --- robust statistics ---------------------------------------------------------------------
def _stats_sample(data: np.ndarray, rows: list[int], clean: np.ndarray | None):
    """((n_rows, m) float32 sample, block length or None): contiguous blocks, preferring clean ones."""
    n = data.shape[1]
    if n <= STATS_BLOCKS * STATS_BLOCK_LEN:
        if clean is not None and clean.sum() >= min(n, 1000):
            return np.asarray(data[rows][:, clean], np.float32), None
        return np.asarray(data[rows], np.float32), None
    starts = np.linspace(0, n - STATS_BLOCK_LEN, STATS_BLOCKS * 2).astype(np.int64)
    if clean is not None:
        ok = [s for s in starts if clean[s:s + STATS_BLOCK_LEN].all()]
        if len(ok) >= STATS_BLOCKS // 4:
            starts = np.asarray(ok)
    starts = starts[np.linspace(0, len(starts) - 1, min(STATS_BLOCKS, len(starts))).astype(np.int64)]
    return np.concatenate([np.asarray(data[rows, s:s + STATS_BLOCK_LEN], np.float32) for s in starts], axis=1), \
        STATS_BLOCK_LEN


def robust_stats(data: np.ndarray, rows: list[int], clean: np.ndarray | None):
    """Per-row (median, robust std of x, robust std of diff(x))."""
    out, block = _stats_sample(data, rows, clean)
    med = np.median(out, axis=1)
    sd = MAD_TO_STD * np.median(np.abs(out - med[:, None]), axis=1)
    d = np.diff(out, axis=1)
    if block is not None:                         # drop differences across block joins
        keep = np.ones(d.shape[1], bool)
        keep[block - 1::block] = False
        d = d[:, keep]
    if d.shape[1] == 0:
        sd_d = np.zeros(len(rows), np.float32)
    else:
        sd_d = MAD_TO_STD * np.median(np.abs(d - np.median(d, axis=1, keepdims=True)), axis=1)
    return med.astype(np.float32), sd.astype(np.float32), sd_d.astype(np.float32)


# --- detection -----------------------------------------------------------------------------
def detect(data: np.ndarray, rows: list[int], fs: float, p, clean: np.ndarray | None):
    """Per checked row: raw detection runs (sample indices) and per-detector counts."""
    n = data.shape[1]
    nr = len(rows)
    med, sd, sd_d = robust_stats(data, rows, clean)
    inf = np.float32(np.inf)
    amp_rel = np.where(sd > 0, p.amp_k * sd, inf).astype(np.float32) if p.amplitude and p.amp_k > 0 else None
    amp_abs = np.float32(p.amp_abs_uv) if p.amplitude and p.amp_abs_uv > 0 else None
    jump_thr = np.where(sd_d > 0, p.jump_k * sd_d, inf).astype(np.float32) if p.jump and p.jump_k > 0 else None
    h = max(2, int(round(p.flat_window_ms * fs / 1000.0)) // 2) if p.flat else 0   # half window

    chunk = max(CHUNK_ELEMENTS // max(nr, 1), 4 * max(h, 1))
    if h:
        chunk -= chunk % h
    run_r, run_s, run_e = [], [], []
    counts = {"amplitude": 0, "jump": 0, "flat": 0}
    blk_mean, blk_var, blk_n = [], [], []
    sel = slice(None) if rows == list(range(data.shape[0])) else rows
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        seg = np.asarray(data[sel, s:min(n, e + 1)], np.float32)   # +1 sample for the jump diff
        L = seg.shape[1]
        flags = np.zeros((nr, L), bool)
        if amp_rel is not None or amp_abs is not None:
            f = np.zeros((nr, L), bool)
            if amp_rel is not None:
                f |= np.abs(seg - med[:, None]) > amp_rel[:, None]
            if amp_abs is not None:
                f |= np.abs(seg) > amp_abs
            counts["amplitude"] += int(np.count_nonzero(f[:, :e - s]))
            flags |= f
        if jump_thr is not None and L > 1:
            j = np.abs(np.diff(seg, axis=1)) > jump_thr[:, None]
            counts["jump"] += int(np.count_nonzero(j[:, :e - s]))
            flags[:, :-1] |= j
            flags[:, 1:] |= j
        if flags.any():
            r, a, b = _runs(flags)
            run_r.append(r)
            run_s.append(a + s)
            run_e.append(b + s)
        if h:
            core = seg[:, :e - s]
            nb = core.shape[1] // h
            if nb:
                blocks = core[:, :nb * h].reshape(nr, nb, h)
                blk_mean.append(blocks.mean(axis=2, dtype=np.float64))
                blk_var.append(blocks.var(axis=2, dtype=np.float64))
                blk_n.append(np.full(nb, h))
            rest = core.shape[1] - nb * h
            if rest:                                   # only in the last chunk
                tail = core[:, nb * h:]
                blk_mean.append(tail.mean(axis=1, dtype=np.float64)[:, None])
                blk_var.append(tail.var(axis=1, dtype=np.float64)[:, None])
                blk_n.append(np.array([rest]))

    if h and blk_mean:
        m = np.concatenate(blk_mean, axis=1)
        v = np.concatenate(blk_var, axis=1)
        cnt = np.concatenate(blk_n).astype(np.float64)
        edges = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
        if m.shape[1] >= 2:   # window = two neighbouring half-windows (exact pooled variance)
            n1, n2 = cnt[:-1], cnt[1:]
            tot = n1 + n2
            var = (n1 * v[:, :-1] + n2 * v[:, 1:]) / tot + n1 * n2 * (m[:, :-1] - m[:, 1:]) ** 2 / tot ** 2
            w_start, w_end = edges[:-2], edges[2:]
        else:
            var, w_start, w_end = v, edges[:-1], edges[1:]
        flat = np.sqrt(np.maximum(var, 0)) < p.flat_std_uv
        r, k = np.nonzero(flat)
        counts["flat"] = int(len(r))
        run_r.append(r)
        run_s.append(w_start[k])
        run_e.append(w_end[k])

    if run_r:
        rr = np.concatenate(run_r)
        ss = np.concatenate(run_s).astype(np.int64)
        ee = np.concatenate(run_e).astype(np.int64)
    else:
        rr = ss = ee = np.zeros(0, np.int64)
    per_row = []
    for i in range(nr):
        k = rr == i
        per_row.append((ss[k], ee[k]))
    return per_row, counts


def auto_marks(x: SignalData, p, replace: bool) -> tuple[list[list[float]], list, dict]:
    """(bad intervals in absolute s, new bad channels, report) found in x with the detector settings
    of `p` (the block's params). replace: upstream marks are dropped, so every chosen channel is
    checked and the statistics use all the data."""
    n = x.n_samples
    if n == 0 or x.n_channels == 0:
        raise ValueError("Empty signal.")
    if not (p.amplitude or p.jump or p.flat):
        warn("All detectors are off: nothing marked automatically.")
    rows = select_rows(x.channels, p.channels)
    if not replace:
        rows = [r for r in rows if x.channels[r] not in set(x.bad_channels)]
    fs = float(x.fs)
    if replace:              # upstream marks are dropped, but samples that are not numbers never count
        nf = nonfinite_samples(x, rows=rows)
        clean = None if nf is None else ~nf
        if nf is not None:
            warn(NOT_NUMBERS)
    else:
        clean = good_mask(x, rows=rows)
        clean = None if clean.all() else clean
    per_row, counts = detect(x.data, rows, fs, p, clean) if rows else ([], {"amplitude": 0, "jump": 0, "flat": 0})

    pad = int(round(p.padding_ms * fs / 1000.0))
    gap = int(round(p.min_gap_ms * fs / 1000.0))
    frac_limit = p.bad_channel_fraction / 100.0
    new_bad, keep_s, keep_e, ch_frac = [], [], [], {}
    for r, (s, e) in zip(rows, per_row):
        if len(s) == 0:
            continue
        s, e = merge_runs(np.clip(s - pad, 0, n), np.clip(e + pad, 0, n), gap)
        frac = float((e - s).sum()) / n
        ch_frac[x.channels[r]] = round(frac, 4)
        if frac > frac_limit:
            new_bad.append(x.channels[r])
        elif p.scope == SCOPE_ANY:
            keep_s.append(s)
            keep_e.append(e)

    intervals: list[list[float]] = []
    marked_samples = 0
    if keep_s:
        s, e = merge_runs(np.concatenate(keep_s), np.concatenate(keep_e), gap)
        t0 = float(x.t0)
        intervals = [[t0 + a / fs, t0 + b / fs] for a, b in zip(s.tolist(), e.tolist())]
        marked_samples = int((e - s).sum())

    marked_s = marked_samples / fs
    frac = marked_samples / n
    report = {"intervals": len(intervals), "marked_s": round(marked_s, 4), "marked_fraction": round(frac, 4),
              "new_bad_channels": new_bad, "checked_channels": len(rows),
              "detections": counts, "channel_marked_fraction": ch_frac}
    if frac > WARN_FRACTION:
        warn(f"{frac:.0%} of the recording marked as artifact ({marked_s:.1f} s): thresholds may be too strict.")
    if rows and len(new_bad) > WARN_FRACTION * len(rows):
        warn(f"{len(new_bad)} of {len(rows)} checked channels marked bad.")
    return intervals, new_bad, report
