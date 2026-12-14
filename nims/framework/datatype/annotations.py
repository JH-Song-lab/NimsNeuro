"""Artifact annotations: bad time intervals and bad channels that travel with the data.

Marking never cuts data. Each block decides how to respect the marks, using these helpers:

    rows = good_rows(x)                 # channels not marked bad (e.g. CAR reference, detection)
    mask = good_mask(x)                 # per-sample True where no bad interval (e.g. statistics)
    for a, b in good_segments(x): ...   # contiguous clean sample ranges (e.g. Welch per segment)
    keep = ~in_bad_intervals(x, t)      # drop events (e.g. spike peaks) inside bad intervals

Samples that are not numbers (NaN / inf, e.g. from an Expression or a file) count like a bad interval in
good_mask / good_segments: by default where any channel not marked bad has one, with rows=[...] only those
channels' (a block
that measures each channel on its own passes [row]), with rows=() none (a block that handles them itself). A
warning says so once per block run. Which samples are not numbers is found once per data array and kept
(nonfinite_samples): data still in its file is read once for it; data computed from other data (a filter, a
reference, ...) counts as all numbers when what it is computed from is.

Blocks that create or edit marks return `annotate(x, intervals=..., channels=...)`.
Time is absolute seconds (same clock as SignalData.time()), so marks survive Time editor cuts.
"""
from __future__ import annotations

import weakref

import numpy as np

from nims.framework.core.warnings import warn

NOT_NUMBERS = "Some samples are not numbers (NaN / inf): they are left out like bad intervals."
_SCAN_VALUES = 1 << 24                    # values per piece when looking for them in data held in memory
_NONFINITE: dict[int, dict] = {}          # id(data array) -> {rows key: per-sample mask or None}


def merge_intervals(intervals) -> list[list[float]]:
    """Sort and merge overlapping/touching [a, b] intervals; drops empty ones."""
    iv = sorted([float(a), float(b)] for a, b in intervals if float(b) > float(a))
    out: list[list[float]] = []
    for a, b in iv:
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def annotate(x, intervals=None, channels=None, replace: bool = False):
    """Copy of `x` with bad intervals/channels added (or replaced). Data is untouched."""
    new_iv = list(intervals or [])
    new_ch = list(channels or [])
    if not replace:
        new_iv = [list(iv) for iv in x.bad_intervals] + new_iv
        new_ch = list(x.bad_channels) + [c for c in new_ch if c not in x.bad_channels]
    kw = {f: getattr(x, f) for f in x.__dataclass_fields__}
    kw["bad_intervals"] = merge_intervals(new_iv)
    kw["bad_channels"] = [c for c in dict.fromkeys(new_ch)]
    return type(x)(**kw)


def good_rows(x) -> list[int]:
    """Data rows whose channel is not marked bad."""
    bad = set(x.bad_channels)
    return [i for i, c in enumerate(x.channels) if c not in bad]


def _scan(data, rows) -> np.ndarray | None:
    """Per-sample True where a sample of `rows` (None = all) is NaN / inf; None when there is none."""
    from nims.framework.datatype.lazy import LazyArray
    n = int(data.shape[1])
    out = np.zeros(n, bool)
    if isinstance(data, LazyArray):
        for a, b in data.blocks():
            blk = data.read(None if rows is None else list(rows), a, b)
            out[a:b] = ~np.isfinite(blk).all(axis=0)
    else:
        arr = np.asarray(data)
        if not np.issubdtype(arr.dtype, np.inexact):
            return None
        sel = arr if rows is None else arr[list(rows)]
        step = max(1, _SCAN_VALUES // max(1, sel.shape[0]))
        for a in range(0, n, step):
            out[a:a + step] = ~np.isfinite(sel[:, a:a + step]).all(axis=0)
    return out if out.any() else None


def _source_all_numbers(data) -> bool:
    """A computed array (filter, reference, ...) whose sources hold only numbers: assumed to hold only numbers."""
    from nims.framework.datatype.lazy import ComputedArray
    src = data
    while isinstance(src, ComputedArray):
        src = src.source
    return src is not data and getattr(src, "ndim", 0) == 2 and _nonfinite_of(src, None) is None


def _nonfinite_of(data, rows) -> np.ndarray | None:
    key = None if rows is None else tuple(int(r) for r in rows)
    cache = _NONFINITE.get(id(data))
    if cache is not None and key in cache:
        return cache[key]
    from nims.framework.datatype.lazy import ComputedArray
    if isinstance(data, ComputedArray) and _source_all_numbers(data):
        found = None
    else:
        found = _scan(data, key)
    if cache is None:
        cache = _NONFINITE[id(data)] = {}
        try:   # forget it with the array (ids are reused)
            weakref.finalize(data, _NONFINITE.pop, id(data), None)
        except TypeError:   # an object without weak references: not kept
            _NONFINITE.pop(id(data), None)
            return found
    cache[key] = found
    return found


def nonfinite_samples(x, rows=None) -> np.ndarray | None:
    """Per-sample True where a sample of `rows` of x.data (None = every channel not marked bad) is not a number
    (NaN / inf); None when every sample is a number. Kept per data array, so asking again costs nothing."""
    data = getattr(x, "data", None)
    if data is None or getattr(data, "ndim", 0) != 2:
        return None
    if rows is None and getattr(x, "bad_channels", None):
        rows = good_rows(x)          # a channel marked bad is left out anyway (often dead or all NaN)
    if rows is not None and not len(rows):
        return None
    return _nonfinite_of(data, rows)


def _samples(v: float) -> float:
    """A position in samples, put on the sample when it is off only by rounding (an interval edge of 102.2 s on a
    recording starting at 100 s is sample 2.2 × fs, not one more): the same marks give the same samples whatever
    the recording's start time."""
    r = round(v)
    return float(r) if abs(v - r) < 1e-6 else v


def good_mask(x, n_samples: int | None = None, t0: float | None = None, rows=None) -> np.ndarray:
    """Boolean per-sample mask (True = clean) for continuous data: no bad interval and, for x's own samples, every
    sample of `rows` a number (None = channels not marked bad, () = not checked; module docstring)."""
    n = x.n_samples if n_samples is None else n_samples
    start = getattr(x, "t0", 0.0) if t0 is None else t0
    mask = np.ones(n, bool)
    for a, b in x.bad_intervals:
        i = max(0, int(np.floor(_samples((a - start) * x.fs))))
        j = min(n, int(np.ceil(_samples((b - start) * x.fs))))
        if j > i:
            mask[i:j] = False
    if n_samples is None and t0 is None:
        nf = nonfinite_samples(x, rows)
        if nf is not None and len(nf) == n:
            mask &= ~nf
            warn(NOT_NUMBERS)
    return mask


def good_segments(x, min_samples: int = 1, rows=None) -> list[tuple[int, int]]:
    """Contiguous clean sample ranges [a, b) at least `min_samples` long (clean: good_mask, with `rows`)."""
    mask = good_mask(x, rows=rows)
    if mask.all():
        return [(0, len(mask))] if len(mask) >= min_samples else []
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    segs = list(zip(edges[::2], edges[1::2]))
    return [(int(a), int(b)) for a, b in segs if b - a >= min_samples]


def in_bad_intervals(x, times) -> np.ndarray:
    """True for each time (s) that falls inside a bad interval."""
    return in_intervals(times, x.bad_intervals)


def in_intervals(times, intervals) -> np.ndarray:
    """True for each time (s) inside one of the [a, b) intervals, a time off an edge only by rounding counting as on
    it (the same answer for t0 + i / fs whatever t0 is; use absolute times)."""
    times = np.asarray(times, dtype=float)
    out = np.zeros(times.shape, bool)
    # rounding of t0 + i / fs: a few float64 steps at these times (far below a sample even for day-long recordings)
    eps = 8 * np.finfo(float).eps * max(1.0, float(np.max(np.abs(times)))) if times.size else 0.0
    for a, b in intervals or []:
        out |= (times >= a - eps) & (times < b - eps)
    return out
