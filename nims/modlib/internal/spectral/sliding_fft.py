"""Analysis: sliding-window Fourier transform with one or more tapers.

The signal is cut into windows of `W` samples that slide along it. Each window has its mean removed,
is multiplied by a taper (a smooth bell that fades the window's edges) and Fourier transformed. With
one Hann taper this is the classic short-time Fourier transform (STFT); with several DPSS (Slepian)
tapers it is the multitaper method (nims/modlib/internal/spectral/multitaper.py): the spectra of the tapers
are averaged, which lowers the noise of the estimate at the cost of a wider frequency peak.

  * `tapered_spectrogram`: continuous recording, power spectral density per window (same scaling
    and frame times as scipy.signal.spectrogram, so STFT and multitaper dB levels are comparable).
  * `epoch_tapered_tfr`: epochs, one window centred at each requested time point. Power is scaled
    so that a sine of amplitude A gives A² (like the wavelets), and the inter-trial coherence (ITC)
    is computed from each taper's phase and averaged over the tapers, weighted by their power (a taper
    that barely sees the rhythm does not dilute it). Time points whose window does
    not fit inside the epoch are NaN.
Work is done a block of windows at a time to keep memory small.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

BLOCK_ELEMENTS = 1 << 22   # windows × tapers × samples handled at once


def tapered_spectrogram(x: np.ndarray, fs: float, tapers: np.ndarray, step: int):
    """x (rows, n_samples); tapers (K, W). Returns (freqs, frame-centre times relative to sample 0,
    psd float32 (rows, n_freqs, n_frames))."""
    x = np.asarray(x, np.float64)
    tapers = np.atleast_2d(np.asarray(tapers, np.float64))
    k, w = tapers.shape
    step = max(1, int(step))
    n_frames = (x.shape[-1] - w) // step + 1 if x.shape[-1] >= w else 0
    freqs = np.fft.rfftfreq(w, 1.0 / fs)
    out = np.empty((x.shape[0], len(freqs), max(n_frames, 0)), np.float32)
    scale = 1.0 / (fs * (tapers ** 2).sum(axis=1))           # density scaling per taper
    one_sided = np.full(len(freqs), 2.0)
    one_sided[0] = 1.0
    if w % 2 == 0:
        one_sided[-1] = 1.0
    per = max(1, BLOCK_ELEMENTS // (k * w))
    for r in range(x.shape[0]):
        frames = sliding_window_view(x[r], w)[::step]       # (n_frames, W) view, no copy
        for a in range(0, n_frames, per):
            seg = frames[a:a + per]
            seg = seg - seg.mean(axis=1, keepdims=True)
            spec = np.fft.rfft(seg[:, None, :] * tapers[None], axis=-1)   # (frames, K, F)
            p = (np.abs(spec) ** 2 * scale[None, :, None]).mean(axis=1) * one_sided
            out[r, :, a:a + len(seg)] = p.T
    times = (w / 2.0 + np.arange(max(n_frames, 0)) * step) / fs
    return freqs, times, out


def epoch_tapered_tfr(x: np.ndarray, fs: float, tapers: np.ndarray, centres: np.ndarray,
                      freq_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """x (n_epochs, n_samples); tapers (K, W); centres: sample indices of the output times;
    freq_idx: rfft bins kept. Returns (power, itc), each (len(freq_idx), len(centres)), NaN where the
    window does not fit inside the epoch."""
    x = np.asarray(x, np.float64)
    tapers = np.atleast_2d(np.asarray(tapers, np.float64))
    k, w = tapers.shape
    e, n = x.shape
    centres = np.asarray(centres, int)
    power = np.full((len(freq_idx), len(centres)), np.nan)
    itc = np.full_like(power, np.nan)
    if n < w:
        return power, itc
    starts = centres - w // 2
    ok = np.flatnonzero((starts >= 0) & (starts + w <= n))
    gain = (np.abs(tapers.sum(axis=1)) ** 2).mean()            # response to a sine at a bin centre
    gain = gain if gain > 0 else 1.0
    view = sliding_window_view(x, w, axis=1)                   # (E, n - W + 1, W) view
    per = max(1, BLOCK_ELEMENTS // (e * k * w))
    for a in range(0, len(ok), per):
        cols = ok[a:a + per]
        seg = view[:, starts[cols], :]                         # (E, T, W)
        seg = seg - seg.mean(axis=-1, keepdims=True)
        spec = np.fft.rfft(seg[:, :, None, :] * tapers[None, None], axis=-1)[..., freq_idx]  # (E, T, K, F)
        mag = np.abs(spec)
        per_taper = (mag ** 2).mean(axis=0)                                  # (T, K, F)
        power[:, cols] = (4.0 * per_taper.mean(axis=1) / gain).T
        unit = spec / np.where(mag > 0, mag, 1.0)
        weight = per_taper / np.maximum(per_taper.sum(axis=1, keepdims=True), np.finfo(float).tiny)
        itc[:, cols] = (np.abs(unit.mean(axis=0)) * weight).sum(axis=1).T  # power-weighted over tapers
    return power, itc
