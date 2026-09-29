"""Feature: power in the classic frequency bands (Simpson integration). Legacy UItest.get_band_power."""
from __future__ import annotations

import numpy as np
from scipy import integrate

BANDS = [("Delta", 0.5, 4), ("Theta", 4, 8), ("Alpha", 8, 13), ("Beta", 13, 30),
         ("Gamma", 30, 80), ("High Gamma", 80, 150)]


def band_power(freqs: np.ndarray, psd: np.ndarray, low: float, high: float) -> float:
    idx = np.logical_and(freqs >= low, freqs <= high)
    if idx.sum() < 2:
        return float("nan")
    return float(integrate.simpson(psd[idx], x=freqs[idx]))


def band_powers(freqs: np.ndarray, psd: np.ndarray) -> list[tuple[str, float]]:
    return [(name, band_power(freqs, psd, lo, hi)) for name, lo, hi in BANDS]
