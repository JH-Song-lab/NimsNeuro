"""Feature: a cluster's average waveform with its standard error.

    average_waveform(waves, "mean")    -> (mean, SEM)                SEM = SD / √n
    average_waveform(waves, "median")  -> (median, SE of the median) ≈ 1.2533 × SD / √n (normal data)

The median is the robust choice when a cluster holds a few odd waveforms (overlaps, noise); its standard
error uses the large-sample normal approximation (√(π/2) × SEM).
"""
from __future__ import annotations

import math

import numpy as np

MEDIAN_SE = math.sqrt(math.pi / 2)   # 1.2533


def average_waveform(waves: np.ndarray, stat: str = "mean") -> tuple[np.ndarray, np.ndarray]:
    waves = np.asarray(waves, dtype=np.float64)
    n = len(waves)
    if n == 0:
        return np.zeros(waves.shape[1:]), np.zeros(waves.shape[1:])
    centre = np.median(waves, axis=0) if stat == "median" else waves.mean(axis=0)
    if n < 2:
        return centre, np.zeros_like(centre)
    se = waves.std(axis=0, ddof=1) / math.sqrt(n)
    return centre, se * (MEDIAN_SE if stat == "median" else 1.0)


def draw_style(n: int) -> tuple[int, float]:
    """(alpha 0–255, line width px) for drawing n overlaid waveforms: the more lines, the thinner and
    more transparent, so dense clusters show where most waveforms run instead of a solid block."""
    if n <= 0:
        return 200, 1.2
    # ~3000 / n: overlapping lines add up to about the same ink however many there are
    alpha = int(min(220, max(5, round(3000 / n))))
    width = 1.2 if n <= 20 else 0.8 if n <= 200 else 0.5
    return alpha, width
