"""Artifact annotations: bad time intervals and bad channels that travel with the data.

Marking never cuts data. Each block decides how to respect the marks, using these helpers:

    rows = good_rows(x)                 # channels not marked bad (e.g. CAR reference, detection)
    mask = good_mask(x)                 # per-sample True where no bad interval (e.g. statistics)
    for a, b in good_segments(x): ...   # contiguous clean sample ranges (e.g. Welch per segment)
    keep = ~in_bad_intervals(x, t)      # drop events (e.g. spike peaks) inside bad intervals

Blocks that create or edit marks return `annotate(x, intervals=..., channels=...)`.
Time is absolute seconds (same clock as SignalData.time()), so marks survive Select / time cuts.
"""
from __future__ import annotations

import numpy as np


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


def good_mask(x, n_samples: int | None = None, t0: float | None = None) -> np.ndarray:
    """Boolean per-sample mask (True = clean) for continuous data."""
    n = x.n_samples if n_samples is None else n_samples
    start = getattr(x, "t0", 0.0) if t0 is None else t0
    mask = np.ones(n, bool)
    for a, b in x.bad_intervals:
        i = max(0, int(np.floor((a - start) * x.fs)))
        j = min(n, int(np.ceil((b - start) * x.fs)))
        if j > i:
            mask[i:j] = False
    return mask


def good_segments(x, min_samples: int = 1) -> list[tuple[int, int]]:
    """Contiguous clean sample ranges [a, b) at least `min_samples` long."""
    mask = good_mask(x)
    if mask.all():
        return [(0, len(mask))] if len(mask) >= min_samples else []
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    segs = list(zip(edges[::2], edges[1::2]))
    return [(int(a), int(b)) for a, b in segs if b - a >= min_samples]


def in_bad_intervals(x, times) -> np.ndarray:
    """True for each time (s) that falls inside a bad interval."""
    times = np.asarray(times, dtype=float)
    out = np.zeros(times.shape, bool)
    for a, b in x.bad_intervals:
        out |= (times >= a) & (times < b)
    return out


def clean_fraction(x) -> float:
    return float(good_mask(x).mean()) if x.n_samples else 1.0
