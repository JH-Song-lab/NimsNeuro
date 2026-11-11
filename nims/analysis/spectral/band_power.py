"""Feature: power in the classic frequency bands (legacy UItest.get_band_power).

The PSD is integrated over the band. Two rules (INTEGRATIONS):
    Trapezoid (default)  exact for a Welch PSD: a sine of amplitude A gives A² / 2 whichever bin its peak is on.
    Simpson (legacy)     the legacy app's rule (also YASA's). Same result on a smooth (broadband) PSD, but on a
                         peaked one (a rhythm) it weights neighbouring bins 4 : 2 : 4, so a band holding a peak
                         reads up to ~11 % too high or too low depending on which bin the peak falls on. Use it to
                         compare with numbers made by the legacy app or YASA.
"""
from __future__ import annotations

import numpy as np
from scipy import integrate

BANDS = [("Delta", 0.5, 4), ("Theta", 4, 8), ("Alpha", 8, 13), ("Beta", 13, 30),
         ("Gamma", 30, 80), ("High Gamma", 80, 150)]
TRAPEZOID, SIMPSON = "Trapezoid", "Simpson (legacy)"
INTEGRATIONS = [TRAPEZOID, SIMPSON]
INTEGRATION_HELP = ("How the PSD is added up over a band. Trapezoid: exact. Simpson (legacy): the legacy app's / YASA's "
                    "rule — the same on broadband spectra, up to ~11 % off in a band holding a sharp peak")


def band_power(freqs: np.ndarray, psd: np.ndarray, low: float, high: float, method: str = TRAPEZOID) -> float:
    idx = np.logical_and(freqs >= low, freqs <= high)
    if idx.sum() < 2:
        return float("nan")
    if method == SIMPSON:
        return float(integrate.simpson(psd[idx], x=freqs[idx]))
    return float(np.trapezoid(psd[idx], x=freqs[idx]))


def band_powers(freqs: np.ndarray, psd: np.ndarray, method: str = TRAPEZOID) -> list[tuple[str, float]]:
    return [(name, band_power(freqs, psd, lo, hi, method)) for name, lo, hi in BANDS]
