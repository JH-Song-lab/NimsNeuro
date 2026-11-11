"""Feature: picking spikes by drawing on their waveforms or PCA points (manual curation).

    crossing_line(waves, t, p0, p1)   waveforms that cross the segment p0 → p1 (a "cut" across the lines;
                                      a vertical cut picks the waveforms whose value at that time lies on it)
    nearest_waveform(waves, t, x, y)  the waveform passing closest to a clicked point (vertical distance; None
                                      when none passes within max_dist)
    inside_polygon(x, y, vertices)    points inside a polygon of clicked corners (PCA view; even-odd rule)
waves: (n, samples); t: the snippet time axis (same units as the clicked x). All return indices into waves.
"""
from __future__ import annotations

import numpy as np


def crossing_line(waves: np.ndarray, t: np.ndarray, p0, p1) -> np.ndarray:
    (x0, y0), (x1, y1) = p0, p1
    if x1 < x0:
        (x0, y0), (x1, y1) = (x1, y1), (x0, y0)
    if len(waves) == 0:
        return np.zeros(0, np.int64)
    step = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
    if x1 - x0 < step:                                     # a (nearly) vertical cut: the value at that time
        i = int(np.clip(np.searchsorted(t, (x0 + x1) / 2), 0, len(t) - 1))
        if i > 0 and abs(t[i - 1] - (x0 + x1) / 2) < abs(t[i] - (x0 + x1) / 2):
            i -= 1
        v = waves[:, i]
        return np.flatnonzero((v >= min(y0, y1)) & (v <= max(y0, y1)))
    lo, hi = np.searchsorted(t, x0, side="left"), np.searchsorted(t, x1, side="right")
    lo, hi = max(0, lo - 1), min(len(t), hi + 1)        # include the samples around the ends
    seg_t = t[lo:hi]
    slope = (y1 - y0) / (x1 - x0) if x1 != x0 else 0.0
    line = y0 + slope * (seg_t - x0)
    diff = waves[:, lo:hi] - line[None, :]
    inside = (seg_t >= x0) & (seg_t <= x1)
    # a sign change between neighbouring samples that overlaps the segment's time span
    change = np.signbit(diff[:, :-1]) != np.signbit(diff[:, 1:])
    span = inside[:-1] | inside[1:]
    return np.flatnonzero((change & span[None, :]).any(axis=1))


def nearest_waveform(waves: np.ndarray, t: np.ndarray, x: float, y: float,
                     max_dist: float | None = None) -> int | None:
    if len(waves) == 0:
        return None
    i = int(np.clip(np.searchsorted(t, x), 0, len(t) - 1))
    d = np.abs(waves[:, i] - y)
    k = int(np.argmin(d))
    return k if max_dist is None or d[k] <= max_dist else None


def inside_polygon(x: np.ndarray, y: np.ndarray, vertices) -> np.ndarray:
    """Indices of the points inside the polygon [(x, y), ...] (closed automatically; ray casting)."""
    v = np.asarray(vertices, np.float64).reshape(-1, 2)
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if len(v) < 3 or len(x) == 0:
        return np.zeros(0, np.int64)
    inside = np.zeros(len(x), bool)
    for (ax, ay), (bx, by) in zip(v, np.roll(v, -1, axis=0)):
        crosses = (ay > y) != (by > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            at = ax + (y - ay) * (bx - ax) / (by - ay)
        inside ^= crosses & (x < at)
    return np.flatnonzero(inside)
