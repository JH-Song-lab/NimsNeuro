"""Analysis: Morlet wavelet time–frequency (complex wavelet convolution).

A complex Morlet wavelet is a sine wave of one frequency under a Gaussian bell. Sliding it along the
signal (convolution, done with the FFT) gives at every sample a complex number: its size is the
amplitude of that frequency around that time, its angle the phase. The wavelets are scaled so that a
sine of amplitude A gives |coefficient| = A, i.e. power A².

`cycles` sets the trade-off: more cycles = a longer wavelet = finer frequency but coarser time
resolution. Cycles can be the same at every frequency ("fixed") or grow linearly from the lowest to
the highest frequency ("increasing", common for EEG / LFP: sharp timing at high frequencies, sharp
frequency at low ones).

Used by
  * the Spectral analysis spectrogram (`wavelet_spectrogram`): one channel of a long recording. To keep
    it fast and small, each frequency is computed on a copy of the signal decimated by a power of two
    (anti-aliased, sampling rate still ≥ 4 × that frequency), the convolution runs chunk by chunk, and
    the power is averaged into time bins (the time step); bad intervals are zeroed before the
    convolution and their time bins are NaN (blank).
  * the Epoch time-frequency block (`wavelet_coefficients`): the complex coefficients of every epoch,
    from which the ERSP (power) and the ITC (phase consistency) are computed.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve, oaconvolve, resample_poly

WAVELET_SD = 3.0          # wavelet support: ± this many standard deviations of its Gaussian
SPACINGS = ["log", "linear"]
CYCLE_MODES = ["fixed", "increasing"]
CHUNK = 1 << 20           # samples per convolution chunk for long recordings


def frequency_grid(fmin: float, fmax: float, n: int, spacing: str = "log") -> np.ndarray:
    """`n` frequencies from fmin to fmax, spaced evenly on a log ("log") or linear scale."""
    lo, hi, n = float(fmin), float(fmax), int(n)
    if n <= 1 or hi == lo:
        return np.array([lo])
    return np.geomspace(lo, hi, n) if spacing == "log" else np.linspace(lo, hi, n)


def cycles_per_frequency(freqs: np.ndarray, cycles: float, mode: str = "fixed",
                         cycles_max: float | None = None) -> np.ndarray:
    """Cycles of every wavelet: `cycles` everywhere ("fixed"), or rising linearly with frequency from
    `cycles` at the lowest to `cycles_max` at the highest frequency ("increasing")."""
    freqs = np.asarray(freqs, float)
    if mode != "increasing" or cycles_max is None or len(freqs) < 2 or freqs[-1] == freqs[0]:
        return np.full(len(freqs), float(cycles))
    frac = (freqs - freqs[0]) / (freqs[-1] - freqs[0])
    return float(cycles) + frac * (float(cycles_max) - float(cycles))


def wavelet_sd(f: float, cycles: float) -> float:
    """Standard deviation (s) of the Gaussian of the `cycles`-cycle wavelet at `f` Hz."""
    return float(cycles) / (2 * np.pi * float(f))


def wavelet_length(f: float, cycles: float) -> float:
    """Total wavelet duration (s): ± WAVELET_SD standard deviations."""
    return 2 * WAVELET_SD * wavelet_sd(f, cycles)


def morlet(f: float, fs: float, cycles: float) -> np.ndarray:
    """Complex Morlet wavelet, scaled so that a sine of amplitude A gives |w * x| = A."""
    sd = wavelet_sd(f, cycles)
    half = int(np.ceil(WAVELET_SD * sd * fs))
    t = np.arange(-half, half + 1) / fs
    gauss = np.exp(-t ** 2 / (2 * sd ** 2))
    return np.exp(2j * np.pi * f * t) * gauss / (gauss.sum() / 2)


def wavelet_coefficients(x: np.ndarray, fs: float, f: float, cycles: float) -> np.ndarray:
    """Complex coefficients of x (..., n_samples) at one frequency (same shape, 'same' convolution)."""
    w = morlet(f, fs, cycles)
    shape = (1,) * (x.ndim - 1) + (len(w),)
    return fftconvolve(x, w.reshape(shape), mode="same", axes=-1)


def epoch_wavelet_tfr(x: np.ndarray, fs: float, freqs: np.ndarray, cycles) -> tuple[np.ndarray, np.ndarray]:
    """x (n_epochs, n_samples) -> (power, itc), each (n_freqs, n_samples).

    power = |c|² averaged over epochs; itc = |mean over epochs of c / |c||. `cycles`: one number or
    one per frequency."""
    x = np.asarray(x, np.float64)
    x = x - x.mean(axis=1, keepdims=True)
    cyc = np.broadcast_to(np.asarray(cycles, float), (len(freqs),))
    power = np.empty((len(freqs), x.shape[1]))
    itc = np.empty_like(power)
    for i, f in enumerate(freqs):
        c = wavelet_coefficients(x, fs, f, cyc[i])
        mag = np.abs(c)
        power[i] = (mag ** 2).mean(axis=0)
        itc[i] = np.abs((c / np.where(mag > 0, mag, 1.0)).mean(axis=0))
    return power, itc


def decimation_factor(fs: float, f: float, limit: int | None = None) -> int:
    """Power-of-two factor that keeps the sampling rate >= 4 x the frequency `f` (and <= `limit`)."""
    q = max(1, int(fs // (4.0 * float(f))))
    if limit is not None:
        q = max(1, min(q, int(limit)))
    return 1 << (q.bit_length() - 1)


def _segment(x: np.ndarray, a: int, b: int) -> np.ndarray:
    """x[a:b] with zeros where a < 0 or b > len(x)."""
    lo, hi = max(a, 0), min(b, len(x))
    if lo == a and hi == b:
        return x[a:b]
    out = np.zeros(b - a)
    if hi > lo:
        out[lo - a:hi - a] = x[lo:hi]
    return out


def _binned_power(xd: np.ndarray, fsd: float, f: float, cycles: float, edges: np.ndarray) -> np.ndarray:
    """Power |w * x|^2 of one frequency on the decimated signal xd, averaged between the sample
    `edges` of the time bins (chunked overlap-add convolution: memory stays small)."""
    w = morlet(f, fsd, cycles)
    h = len(w) // 2
    n_bins = len(edges) - 1
    span = max(1.0, (edges[-1] - edges[0]) / max(n_bins, 1))
    per = max(1, int(CHUNK // span))
    out = np.empty(n_bins)
    for k0 in range(0, n_bins, per):
        k1 = min(n_bins, k0 + per)
        j0, j1 = int(edges[k0]), int(edges[k1])
        c = oaconvolve(_segment(xd, j0 - h, j1 + h), w, mode="valid")   # coefficients of samples j0 ... j1-1
        cum = np.concatenate([[0.0], np.cumsum(np.abs(c) ** 2)])
        e = edges[k0:k1 + 1] - j0
        out[k0:k1] = (cum[e[1:]] - cum[e[:-1]]) / (e[1:] - e[:-1])
    return out


def wavelet_spectrogram(x: np.ndarray, fs: float, freqs: np.ndarray, cycles, step_s: float,
                        bad: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Power of one channel of a continuous recording.

    x (n_samples,), bad: optional bool mask of bad samples. Returns (bin-centre times relative to
    sample 0, power float32 (n_freqs, n_bins)); bins touching a bad sample are NaN. Each frequency
    is computed on a copy of the signal decimated by a power of two (sampling rate >= 4 x f)."""
    x = np.asarray(x, np.float64)
    freqs = np.asarray(freqs, float)
    cyc = np.broadcast_to(np.asarray(cycles, float), (len(freqs),))
    good = None if bad is None or not np.any(bad) else ~np.asarray(bad, bool)
    mean = float(x[good].mean()) if good is not None and good.any() else float(x.mean())
    x = x - mean
    if good is not None:
        x = np.where(good, x, 0.0)  # an artifact must not spread through the long wavelets
    step = max(1, int(round(float(step_s) * fs)))
    n_bins = len(x) // step
    if n_bins < 1:
        raise ValueError("Wavelet spectrogram: the time step is longer than the recording.")
    pyramid = {1: x}
    power = np.empty((len(freqs), n_bins), np.float32)
    bins = np.arange(n_bins + 1) * step
    for i, f in enumerate(freqs):
        q = decimation_factor(fs, f, limit=step)
        while q not in pyramid:
            prev = max(k for k in pyramid if k < q)
            pyramid[prev * 2] = resample_poly(pyramid[prev], 1, 2)
        edges = -(-bins // q)                                 # ceil: first decimated sample of each bin
        power[i] = _binned_power(pyramid[q], fs / q, f, cyc[i], edges)
    times = (bins[:-1] + (step - 1) / 2.0) / fs
    if good is not None:
        cum = np.concatenate([[0], np.cumsum(~good)])
        power[:, (cum[bins[1:]] - cum[bins[:-1]]) > 0] = np.nan
    return times, power


MAX_RESULT_BYTES = 256 * 1024 ** 2   # Spectral analysis wavelet image: widen the time step beyond this


def wavelet_signal_spectrogram(x, rows: list[int], freqs: np.ndarray, cycles, step_s: float, step: dict):
    """SpectrogramData of the given rows of a SignalData (power in signal units², bad bins NaN)."""
    from nims.api import warn
    from nims.api import SpectrogramData
    from nims.api import good_mask

    freqs = np.asarray(freqs, float)
    if not len(freqs) or freqs.min() <= 0:
        raise ValueError("Wavelet: the frequencies must be above 0 Hz.")
    if freqs.max() >= x.fs / 2:
        raise ValueError(f"Wavelet: the highest frequency must be below half the sampling rate ({x.fs / 2:g} Hz).")
    if freqs.max() == freqs.min() and len(freqs) > 1:
        freqs = freqs[:1]
    step_s = max(float(step_s), 1.0 / x.fs)
    n_bins = x.n_samples / (step_s * x.fs)
    need = n_bins * len(freqs) * 4 * max(1, len(rows))
    if need > MAX_RESULT_BYTES:
        step_s *= need / MAX_RESULT_BYTES
        warn(f"Wavelet: time step widened to {step_s * 1000:.4g} ms to keep the result under "
             f"{MAX_RESULT_BYTES / 1024 ** 2:.0f} MB")
    out, times = [], None
    for r in rows:
        clean = good_mask(x, rows=[r])      # this channel's bad samples (bad intervals, not numbers)
        times, p = wavelet_spectrogram(x.data[r], x.fs, freqs, cycles, step_s, None if clean.all() else ~clean)
        out.append(p)
    names = [x.channel_names[r] for r in rows] if x.channel_names else []
    return SpectrogramData(freqs=freqs, times=x.t0 + times, sxx=np.stack(out).astype(np.float32),
                           method="Morlet wavelet",
                           **dict(x.inherit(), channels=[x.channels[r] for r in rows], channel_names=names,
                                  history=list(x.history) + [step], **x.power_units(per_hz=False)))
