"""Analysis: spectrogram (short-time Fourier power), used by the Spectral analysis. Legacy UItest.spectrogram.

Annotation aware: time frames whose window overlaps a bad interval are set to NaN (shown blank).
Without annotations the result is exactly scipy.signal.spectrogram (legacy).
This is the "STFT" method; the Morlet wavelet and multitaper alternatives are in wavelet.py and
multitaper.py (chosen through tfr_methods.py). `bad_frames` is shared with the multitaper method.
"""
from __future__ import annotations


import numpy as np
from scipy import signal

from nims.api import SignalData, SpectrogramData, good_mask


def bad_frames(x: SignalData, n_frames: int, window: int, step: int, rows=None) -> np.ndarray:
    """True for every frame [i*step, i*step + window) that touches a bad interval (or a sample of `rows` that is
    not a number; None = the channels not marked bad)."""
    out = np.zeros(n_frames, bool)
    if n_frames == 0:
        return out
    clean = good_mask(x, rows=rows)
    if clean.all():
        return out
    bad = np.concatenate([[0], np.cumsum(~clean)])  # bad samples before index k
    starts = np.arange(n_frames) * step
    ends = np.minimum(starts + window, x.n_samples)
    return (bad[ends] - bad[starts]) > 0


def spectrogram_rows(x: SignalData, rows: list[int], window: int, overlap: float):
    """(freqs, absolute times, sxx float32 [len(rows), n_freqs, n_frames]); bad frames are NaN."""
    window = min(int(window), x.n_samples)
    noverlap = int(window * overlap * 0.01)
    f, t, sxx = signal.spectrogram(x.data[rows], fs=x.fs, nperseg=window, noverlap=noverlap, axis=-1)
    sxx = sxx.astype(np.float32)
    mask = bad_frames(x, sxx.shape[-1], window, window - noverlap, rows)
    if mask.any():
        sxx[..., mask] = np.nan
    return f, x.t0 + t, sxx


def compute_spectrogram(x: SignalData, rows: list[int], window: int, overlap: float, step: dict) -> SpectrogramData:
    f, t, sxx = spectrogram_rows(x, rows, window, overlap)
    names = [x.channel_names[r] for r in rows] if x.channel_names else []
    return SpectrogramData(freqs=f, times=t, sxx=sxx,
                           **dict(x.inherit(), channels=[x.channels[r] for r in rows], channel_names=names,
                                  history=list(x.history) + [step], **x.power_units()))
