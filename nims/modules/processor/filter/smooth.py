"""Block: smoothing (Median / Gaussian / Savitzky-Golay). Legacy UItest.smoothFilter.

The window and sigma are in milliseconds, so the smoothing is as wide in time whatever the sampling rate; the
history records the samples they came to. Each setting shows only for the methods that use it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d

from nims.api import SignalData, param, processor, to_dict

MEDIAN, GAUSSIAN, SAVGOL = "Median", "Gaussian", "Savitzky-Golay"


@dataclass
class SmoothParams:
    method: str = param(MEDIAN, label="Method", choices=[MEDIAN, GAUSSIAN, SAVGOL])
    window_ms: float = param(5.0, label="Window (ms)", min=0.0, decimals=3,
                             help="Width of the median / Savitzky-Golay window (made an odd number of samples)",
                             show=lambda p: p.method in (MEDIAN, SAVGOL))
    order: int = param(3, label="Order", min=0, max=10, help="Savitzky-Golay polynomial order",
                       show=lambda p: p.method == SAVGOL)
    sigma_ms: float = param(2.0, label="Sigma (ms)", min=0.0, decimals=3, help="Gaussian width (standard deviation)",
                            show=lambda p: p.method == GAUSSIAN)


def _odd_window(window: int, n: int) -> int:
    """Legacy rule: force odd, not longer than the data, at least 1."""
    if window % 2 == 0:
        window += 1
    window = min(window, n if n % 2 == 1 else n - 1)
    return max(window, 1)


def window_samples(p: SmoothParams, fs: float) -> int:
    return max(1, int(round(p.window_ms * fs / 1000.0)))


def smooth_1d(d: np.ndarray, p: SmoothParams, fs: float) -> np.ndarray:
    if p.method == MEDIAN:
        return signal.medfilt(d, kernel_size=_odd_window(window_samples(p, fs), len(d)))
    if p.method == GAUSSIAN:
        sigma = p.sigma_ms * fs / 1000.0
        return gaussian_filter1d(d, sigma=sigma) if sigma > 0 else d
    if p.method == SAVGOL:
        window = _odd_window(window_samples(p, fs), len(d))
        return signal.savgol_filter(d, window_length=window, polyorder=min(p.order, window - 1))
    return d


@processor("Smooth", inputs={"in": SignalData}, outputs={"out": SignalData},
           params=SmoothParams)
def smooth(p: SmoothParams, **inputs) -> SignalData:
    """Per-channel smoothing: median, Gaussian or Savitzky-Golay (widths in ms)."""
    x: SignalData = inputs["in"]
    y = np.stack([smooth_1d(np.asarray(row, np.float64), p, x.fs) for row in x.data]) if x.n_channels else x.data
    used = ({"sigma_samples": round(p.sigma_ms * x.fs / 1000.0, 3)} if p.method == GAUSSIAN else
            {"window_samples": _odd_window(window_samples(p, x.fs), max(1, x.n_samples))})
    return x.derive(y.astype(np.float32, copy=False), {"op": "Smooth", **to_dict(p), **used})
