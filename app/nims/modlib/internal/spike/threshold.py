"""Feature: threshold spike detection on one channel.

Same algorithm as legacy UItest.spikeDetect_highThreshold / _lowThreshold / _bothThreshold,
vectorized (the legacy version looped over every sample in Python):

1. take every sample beyond the threshold
2. merge samples whose gap is <= merge ticks into one event
3. the event's peak is its most extreme sample (first one on ties)
4. keep peaks whose [peak - pre, peak + post) window lies inside the data
"""
from __future__ import annotations

import numpy as np

HIGH, LOW, BOTH = "High", "Low", "Both"


def detect_peaks(data: np.ndarray, mode: str, high: float, low: float,
                 pre: int, post: int, merge: int) -> np.ndarray:
    """Sample indices of detected spike peaks."""
    data = np.asarray(data)
    if mode == HIGH:
        points = np.flatnonzero(data > high)
        score = data[points]                  # max value wins
    elif mode == LOW:
        points = np.flatnonzero(data < low)
        score = -data[points]                 # min value wins
    elif mode == BOTH:
        points = np.flatnonzero((data > high) | (data < low))
        score = np.abs(data[points])          # largest deflection wins
    else:
        raise ValueError(f"Unknown mode {mode}")
    if len(points) == 0:
        return np.zeros(0, np.int64)

    group = np.concatenate([[0], np.cumsum(np.diff(points) > merge)])
    # per group: highest score, then earliest position (legacy list.index / max semantics)
    order = np.lexsort((points, -score, group))
    first = np.concatenate([[True], group[order][1:] != group[order][:-1]])
    peaks = points[order][first]

    n = len(data)
    keep = (peaks - pre > 0) & (peaks + post < n - 1)
    return peaks[keep].astype(np.int64)


MAD_SCALE = 0.6745          # median(|x|) / 0.6745 = σ of Gaussian noise
NOISE_MAX_SAMPLES = 2_000_000  # longer channels: σ from evenly spaced samples (same value to ~0.1 %)


def noise_sigma(data: np.ndarray, keep=None) -> float:
    """Robust noise level of one channel: median(|x|) / 0.6745 (Quiroga et al. 2004).

    Spikes barely move the median, unlike the standard deviation. `keep(indices) -> bool mask` drops
    samples (e.g. inside artifact intervals); samples that are not numbers (NaN / inf) are left out too. NaN when no
    sample is left."""
    data = np.asarray(data)
    step = max(1, -(-len(data) // NOISE_MAX_SAMPLES))
    idx = np.arange(0, len(data), step)
    if keep is not None:
        idx = idx[keep(idx)]
    vals = data[idx]
    finite = np.isfinite(vals)
    if not finite.all():                 # one NaN would make the median NaN: no threshold, no spike on the channel
        vals = vals[finite]
    if len(vals) == 0:
        return float("nan")
    return float(np.median(np.abs(vals))) / MAD_SCALE


def merge_ticks(mode: str, pre: int, post: int, merge_window_s: float, fs: float) -> int:
    """Legacy rule: High/Low merge within (pre+post)/4 ticks; Both uses the merge window setting."""
    if mode == BOTH:
        return round(merge_window_s * fs)
    return round((pre + post) / 4)
