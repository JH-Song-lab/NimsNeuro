"""Block: smoothing (Median / Gaussian / Savitzky-Golay). Legacy UItest.smoothFilter."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d

from nims.framework.core.params import param, to_dict
from nims.framework.core.registry import processor
from nims.framework.datatype import SignalData


@dataclass
class SmoothParams:
    method: str = param("Median", label="Method", choices=["Median", "Gaussian", "Savitzky-Golay"])
    window: int = param(5, label="Window (pts)", min=1, max=100001, help="Median and Savitzky-Golay")
    order: int = param(3, label="Order", min=0, max=10, help="Savitzky-Golay polynomial order")
    sigma: float = param(2.0, label="Sigma (pts)", min=0.01, help="Gaussian")


def _odd_window(window: int, n: int) -> int:
    """Legacy rule: force odd, not longer than the data, at least 1."""
    if window % 2 == 0:
        window += 1
    window = min(window, n if n % 2 == 1 else n - 1)
    return max(window, 1)


def smooth_1d(d: np.ndarray, p: SmoothParams) -> np.ndarray:
    if p.method == "Median":
        return signal.medfilt(d, kernel_size=_odd_window(p.window, len(d)))
    if p.method == "Gaussian":
        return gaussian_filter1d(d, sigma=p.sigma)
    if p.method == "Savitzky-Golay":
        window = _odd_window(p.window, len(d))
        return signal.savgol_filter(d, window_length=window, polyorder=min(p.order, window - 1))
    return d


@processor("Smooth", inputs={"in": SignalData}, outputs={"out": SignalData},
           params=SmoothParams, category="Filter")
def smooth(p: SmoothParams, **inputs) -> SignalData:
    """Per-channel smoothing: median, Gaussian or Savitzky-Golay."""
    x: SignalData = inputs["in"]
    y = np.stack([smooth_1d(np.asarray(row, np.float64), p) for row in x.data]) if x.n_channels else x.data
    return x.derive(y.astype(np.float32, copy=False), {"op": "Smooth", **to_dict(p)})
