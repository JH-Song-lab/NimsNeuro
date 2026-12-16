"""Block: smoothing (Median / Gaussian / Savitzky-Golay). Legacy UItest.smoothFilter.

The window and sigma are in milliseconds, so the smoothing is as wide in time whatever the sampling rate; the
history records the samples they came to. Each setting shows only for the methods that use it.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d

from nims.api import signal_bytes
from nims.api import SignalData, param, processor, progress, to_dict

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


_DIRECT_RADIUS = 2000      # kernels up to this radius: scipy's direct sum; wider: the same sum through a DCT


@lru_cache(maxsize=4)
def _gaussian_response(n: int, sigma: float) -> np.ndarray:
    """DCT-domain response of scipy's truncated, normalised Gaussian kernel folded onto the 2n period (the same
    for every channel of a signal: computed once). Each of the 2r + 1 lags is evaluated once."""
    r, period = int(4.0 * sigma + 0.5), 2 * n
    folded = np.zeros(period)
    for q in range(-(r // period) - 1, r // period + 1):     # lags m = j + q·2n with |m| ≤ r, j in [0, 2n)
        lo, hi = max(0, -r - q * period), min(period, r - q * period + 1)
        if lo < hi:
            m = np.arange(lo + q * period, hi + q * period, dtype=np.float64)
            folded[lo:hi] += np.exp(-0.5 * (m / sigma) ** 2)
    response = np.fft.rfft(folded / folded.sum()).real[:n]
    response.flags.writeable = False
    return response


def _reach(mask: np.ndarray, r: int) -> np.ndarray:
    """Samples with a `mask` sample within ±r, reflected copies included."""
    if not mask.any():
        return mask
    if r >= len(mask) - 1:
        return np.ones_like(mask)
    c = np.concatenate([[0], np.cumsum(np.pad(mask, r, mode="symmetric"))])
    return (c[2 * r + 1:] - c[:-2 * r - 1]) > 0


def _gaussian_dct(d: np.ndarray, sigma: float) -> np.ndarray:
    """gaussian_filter1d(d, sigma) (mode 'reflect', truncate 4) in O(n log n) time and O(n) memory.

    The 'reflect' extension is the half-sample-symmetric one a DCT-II assumes, so the convolution with the
    (symmetric) kernel is a product in the DCT domain; the kernel's response comes from the same truncated,
    normalised kernel scipy uses, folded onto the 2n period. Equal to the direct sum up to rounding. A sigma over
    4 × the length flattens the channel to its mean (every response above k=0 is < 1e-34; the direct sum differs
    from it only by its cut at 4 sigma, < 1e-4 of the swing). Samples within the kernel's reach of a NaN are NaN,
    of +inf +inf, of -inf -inf, of both infs NaN, as in the direct sum (reflected copies included).
    """
    from scipy import fft
    n = len(d)
    bad = ~np.isfinite(d)
    if sigma > 4.0 * n:
        y = np.full(n, np.mean(d[~bad]) if (~bad).any() else np.nan)
    else:
        y = fft.idct(fft.dct(np.where(bad, 0.0, d), type=2) * _gaussian_response(n, float(sigma)), type=2)
    if bad.any():
        r = int(4.0 * sigma + 0.5)
        pos, neg = _reach(d == np.inf, r), _reach(d == -np.inf, r)
        y[pos] = np.inf
        y[neg] = -np.inf
        y[(pos & neg) | _reach(np.isnan(d), r)] = np.nan
    return y


def smooth_1d(d: np.ndarray, p: SmoothParams, fs: float) -> np.ndarray:
    if p.method == MEDIAN:
        return signal.medfilt(d, kernel_size=_odd_window(window_samples(p, fs), len(d)))
    if p.method == GAUSSIAN:
        sigma = p.sigma_ms * fs / 1000.0
        if sigma <= 0:
            return d
        return gaussian_filter1d(d, sigma=sigma) if int(4.0 * sigma + 0.5) <= _DIRECT_RADIUS else _gaussian_dct(d, sigma)
    if p.method == SAVGOL:
        window = _odd_window(window_samples(p, fs), len(d))
        return signal.savgol_filter(d, window_length=window, polyorder=min(p.order, window - 1))
    return d


def memory(p: SmoothParams, inputs) -> int:
    """Bytes needed: every channel in float64, the stacked result, and one channel's smoothing work (the DCT of a
    wide Gaussian more)."""
    x = inputs.get("in")
    wide = p.method == GAUSSIAN and int(4.0 * p.sigma_ms * x.fs / 1000.0 + 0.5) > _DIRECT_RADIUS
    return int(6.5 * signal_bytes(x)) + (64 * x.n_samples if wide else 0)


@processor("Smooth", inputs={"in": SignalData}, outputs={"out": SignalData},
           params=SmoothParams, memory=memory)
def smooth(p: SmoothParams, **inputs) -> SignalData:
    """Per-channel smoothing: median, Gaussian or Savitzky-Golay (widths in ms)."""
    x: SignalData = inputs["in"]
    rows = []
    for i in range(x.n_channels):                  # progress per channel; stops here on Stop
        progress(i, x.n_channels, "channels")
        rows.append(smooth_1d(np.asarray(x.data[i], np.float64), p, x.fs))
    y = np.stack(rows) if x.n_channels else x.data
    used = ({"sigma_samples": round(p.sigma_ms * x.fs / 1000.0, 3)} if p.method == GAUSSIAN else
            {"window_samples": _odd_window(window_samples(p, x.fs), max(1, x.n_samples))})
    return x.derive(y.astype(np.float32, copy=False), {"op": "Smooth", **to_dict(p), **used})
