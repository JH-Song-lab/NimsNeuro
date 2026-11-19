"""Replace short windows of a recording (stimulation pulses, saturated stretches): the code shared by Stim
artifact removal and Saturation blanking.

Methods (the block's `method` choice):
  * Linear interpolation: a straight line from the last sample before the window to the first after it.
  * Cubic (smooth join): a smooth cubic curve (PCHIP) fitted to `ctx` samples on both sides; falls back to
    linear when the context is too short.
  * Mean of surrounding samples: a constant, the mean of `ctx` samples before and after the window.
  * Zero: set to 0.
Windows that overlap or touch are joined first (merge_windows); context samples never come from a
neighbouring window; a window at the recording's start / end is filled from the side that exists.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

LINEAR = "Linear interpolation"
CUBIC = "Cubic (smooth join)"
MEAN = "Mean of surrounding samples"
ZERO = "Zero"
METHODS = [LINEAR, CUBIC, MEAN, ZERO]
CHUNK_ELEMENTS = 1 << 22


def merge_windows(starts: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sort and join [start, end) windows that overlap or touch."""
    if not len(starts):
        return starts, ends
    order = np.argsort(starts, kind="stable")
    s, e = starts[order], ends[order]
    reach = np.maximum.accumulate(e)
    new = np.ones(len(s), bool)
    new[1:] = s[1:] > reach[:-1]
    idx = np.flatnonzero(new)
    return s[idx], np.maximum.reduceat(e, idx)


def _ranges(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Concatenation of arange(lo_k, hi_k) over k (vectorized)."""
    lengths = hi - lo
    return np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths) + np.repeat(lo, lengths)


def _side_means(data, lo, hi):
    """(C, m) mean of data[:, lo_k:hi_k] per window (NaN where empty)."""
    out = np.full((data.shape[0], len(lo)), np.nan)
    ok = np.flatnonzero(hi > lo)
    if len(ok):
        lengths = hi[ok] - lo[ok]
        vals = np.asarray(data[:, _ranges(lo[ok], hi[ok])], np.float64)
        out[:, ok] = np.add.reduceat(vals, np.cumsum(lengths) - lengths, axis=1) / lengths
    return out


def _fill_ramp(y, s, e, left, right, ramp: bool):
    """Write left -> right (linear ramp, or the constant mean) into the windows [s, e)."""
    lengths = e - s
    seg = np.repeat(np.arange(len(s)), lengths)
    cols = _ranges(s, e)
    if ramp:
        w = (cols - (s[seg] - 1)) / (lengths[seg] + 1.0)
        y[:, cols] = left[:, seg] * (1 - w) + right[:, seg] * w
    else:
        y[:, cols] = 0.5 * (left[:, seg] + right[:, seg])


def _one_sided(left, right):
    """Windows at the recording edges: copy the available side; zero when neither side exists."""
    left, right = left.copy(), right.copy()
    nl, nr = np.isnan(left), np.isnan(right)
    left[nl] = right[nl]
    right[nr] = left[nr]
    left[np.isnan(left)] = 0.0
    right[np.isnan(right)] = 0.0
    return left, right


def remove_windows(data: np.ndarray, s: np.ndarray, e: np.ndarray, method: str, ctx: int) -> np.ndarray:
    """float32 copy of `data` with the merged windows [s, e) replaced."""
    y = np.array(data, dtype=np.float32, copy=True)
    n = y.shape[1]
    if not len(s):
        return y
    if method == ZERO:
        for a, b in zip(s, e):
            y[:, a:b] = 0.0
        return y
    prev_end = np.concatenate([[0], e[:-1]])
    next_start = np.concatenate([s[1:], [n]])
    c = 1 if method == LINEAR else max(1, ctx)
    lo_l, hi_l = np.maximum(s - c, prev_end), s
    lo_r, hi_r = e, np.minimum(e + c, next_start)

    if method == CUBIC:
        for k in range(len(s)):
            xs = np.concatenate([np.arange(lo_l[k], hi_l[k]), np.arange(lo_r[k], hi_r[k])])
            if hi_l[k] - lo_l[k] >= 2 and hi_r[k] - lo_r[k] >= 2:
                f = PchipInterpolator(xs, np.asarray(data[:, xs], np.float64), axis=1)
                y[:, s[k]:e[k]] = f(np.arange(s[k], e[k]))
            else:   # too little context (or a recording edge): linear between the nearest samples
                left, right = _one_sided(_side_means(data, np.maximum(s[k:k + 1] - 1, prev_end[k:k + 1]), s[k:k + 1]),
                                         _side_means(data, e[k:k + 1], np.minimum(e[k:k + 1] + 1, next_start[k:k + 1])))
                _fill_ramp(y, s[k:k + 1], e[k:k + 1], left, right, ramp=True)
        return y

    # Linear / Mean: vectorized over chunks of windows (bounded memory)
    cum = np.cumsum(e - s + 2 * c)
    per = max(1, CHUNK_ELEMENTS // max(1, y.shape[0]))
    a = 0
    while a < len(s):
        b = max(a + 1, int(np.searchsorted(cum, (cum[a - 1] if a else 0) + per, side="right")))
        sl = slice(a, b)
        left, right = _one_sided(_side_means(data, lo_l[sl], hi_l[sl]), _side_means(data, lo_r[sl], hi_r[sl]))
        _fill_ramp(y, s[sl], e[sl], left, right, ramp=method == LINEAR)
        a = b
    return y
