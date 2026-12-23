"""Analysis: normalised cross-correlation of channel pairs within ± a maximum lag (FFT based).

For channels A and B (each with its mean removed):

    r(τ) = Σ_t A(t) · B(t + τ) / √(Σ A² · Σ B²)          −1 … 1, r(0) = Pearson correlation

A positive lag means B follows A: if B is A delayed by 5 ms, the peak is at +5 ms.

Long recordings are handled in chunks (overlap-save): each chunk of A is correlated with the matching
stretch of B extended by the maximum lag, one FFT per channel and chunk, so time grows linearly with
the length and memory stays small. Optional downsampling (anti-alias FIR, zero phase) first makes
long, high-rate recordings faster; the lag step is then 1 / the new rate.

Annotation aware: bad channels are the caller's business; samples inside bad intervals are set to 0
after removing the mean of the clean samples, so they add nothing to the sums (only pairs of clean
samples count).
"""
from __future__ import annotations

import numpy as np
from scipy import fft as sfft
from scipy import signal

from nims.api import SignalData, good_mask

MIN_CHUNK = 1 << 16


def _downsample(x: SignalData, rows: list[int], mask: np.ndarray, means: np.ndarray, q: int):
    """Masked, demeaned, decimated copies of `rows` (float32) and the decimated clean mask."""
    n = x.n_samples
    n_out = -(-n // q)
    out = np.zeros((len(rows), n_out), np.float32)
    for k, r in enumerate(rows):
        y = np.where(mask, np.asarray(x.data[r], np.float64) - means[k], 0.0)
        out[k] = signal.decimate(y, q, ftype="fir", zero_phase=True)[:n_out]
    # a decimated sample is clean only if every sample it stands for is clean
    pad = np.ones(n_out * q, bool)
    pad[:n] = mask
    small = pad.reshape(n_out, q).all(axis=1)
    out *= small
    return out, small


def cross_correlation(x: SignalData, rows: list[int], pairs: list[tuple[int, int]], max_lag_s: float,
                      downsample_hz: float = 0.0) -> tuple[np.ndarray, np.ndarray, float]:
    """r(τ) of `pairs` (indices into `rows`) for τ in ± max_lag_s.

    Returns (lags in s, r[len(pairs), n_lags], rate used in Hz)."""
    n = x.n_samples
    if n < 2:
        raise ValueError("No samples")
    mask = good_mask(x, rows=rows)
    if not mask.any():
        raise ValueError("The whole recording is marked bad")
    means = np.array([float(np.mean(np.asarray(x.data[r], np.float64)[mask])) for r in rows])

    q = int(x.fs // downsample_hz) if downsample_hz and downsample_hz > 0 else 1
    if q >= 2:
        arr, mask = _downsample(x, rows, mask, means, q)
        src_rows, means, fs = list(range(len(rows))), np.zeros(len(rows)), x.fs / q
    else:
        arr, src_rows, fs = x.data, list(rows), float(x.fs)
    n = arr.shape[1]
    lag = int(round(max_lag_s * fs))
    lag = max(0, min(lag, n - 1))

    def get(s: int, e: int) -> np.ndarray:
        """Rows [s, e) masked and demeaned, zero outside the recording."""
        out = np.zeros((len(src_rows), e - s))
        a, b = max(s, 0), min(e, n)
        if b > a:
            out[:, a - s:b - s] = np.where(mask[a:b], np.asarray(arr[src_rows, a:b], np.float64) - means[:, None],
                                           0.0)   # not * mask: a NaN left out must not stay NaN
        return out

    chunk = max(MIN_CHUNK, 4 * (2 * lag + 1))
    nfft = sfft.next_fast_len(chunk + 2 * lag)
    ia = [a for a, _ in pairs]
    ib = [b for _, b in pairs]
    num = np.zeros((len(pairs), 2 * lag + 1))
    energy = np.zeros(len(src_rows))
    for s in range(0, n, chunk):
        A = get(s, s + chunk)
        B = get(s - lag, s + chunk + lag)
        energy += (A * A).sum(axis=1)
        FA = np.conj(sfft.rfft(A, nfft, axis=-1))
        FB = sfft.rfft(B, nfft, axis=-1)
        for p in range(len(pairs)):
            num[p] += sfft.irfft(FA[ia[p]] * FB[ib[p]], nfft)[:2 * lag + 1]
    denom = np.sqrt(energy[ia] * energy[ib])
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(denom[:, None] > 0, num / denom[:, None], 0.0)
    lags = np.arange(-lag, lag + 1) / fs
    return lags, np.clip(r, -1.0, 1.0), fs
