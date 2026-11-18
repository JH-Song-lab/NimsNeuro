"""Feature: a frequency band of a signal as an analytic signal (phase and amplitude), shared by PLV, phase-amplitude
coupling and the oscillation event detector.

    z = band_analytic(data, fs, lo, hi)     zero-phase Butterworth band-pass (order 4, forwards and backwards),
                                            then the Hilbert transform: np.angle(z) = phase, np.abs(z) = amplitude
    check_band(fs, lo, hi, what)            readable ValueError when the band does not fit the sampling rate
    edge_samples(fs, lo)                    samples at each end to leave out (filter ringing: 3 cycles of `lo`)
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt

ORDER = 4
EDGE_CYCLES = 3


def check_band(fs: float, lo: float, hi: float, what: str = "band"):
    nyq = fs / 2.0
    if not 0 < lo < hi:
        raise ValueError(f"{what}: 'to' must be above 'from', and 'from' above 0 Hz ({lo:g}–{hi:g} Hz).")
    if hi >= nyq:
        raise ValueError(f"{what}: {hi:g} Hz is not below half the sampling rate ({nyq:g} Hz).")


def band_analytic(data: np.ndarray, fs: float, lo: float, hi: float) -> np.ndarray:
    """Complex analytic signal of `data` (channels × samples, or one row) band-passed to lo–hi Hz."""
    check_band(fs, lo, hi)
    sos = butter(ORDER, [lo, hi], btype="bandpass", fs=fs, output="sos")
    x = np.asarray(data, np.float64)
    pad = min(x.shape[-1] - 1, 3 * int(np.ceil(fs / lo)))
    filtered = sosfiltfilt(sos, x, axis=-1, padlen=max(pad, 0))
    return hilbert(filtered, axis=-1)


def edge_samples(fs: float, lo: float) -> int:
    return int(np.ceil(EDGE_CYCLES * fs / lo))
