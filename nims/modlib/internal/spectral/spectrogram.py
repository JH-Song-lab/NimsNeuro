"""Analysis: spectrogram (short-time Fourier power), used by the Spectral analysis. Legacy UItest.spectrogram.

Annotation aware: time frames whose window overlaps a bad interval are set to NaN (shown blank).
Without annotations the result is exactly scipy.signal.spectrogram (legacy).
This is the "STFT" method; the Morlet wavelet and multitaper alternatives are in wavelet.py and
multitaper.py (chosen through tfr_methods.py). `bad_frames` is shared with the multitaper method.
"""
from __future__ import annotations


import numpy as np
from scipy import signal

from nims.framework.datatype import SignalData, SpectrogramData
from nims.framework.datatype.annotations import good_mask


def bad_frames(x: SignalData, n_frames: int, window: int, step: int) -> np.ndarray:
    """True for every frame [i*step, i*step + window) that touches a bad interval."""
    out = np.zeros(n_frames, bool)
    if not x.bad_intervals or n_frames == 0:
        return out
    bad = np.concatenate([[0], np.cumsum(~good_mask(x))])  # bad samples before index k
    starts = np.arange(n_frames) * step
    ends = np.minimum(starts + window, x.n_samples)
    return (bad[ends] - bad[starts]) > 0


def spectrogram_rows(x: SignalData, rows: list[int], window: int, overlap: float):
    """(freqs, absolute times, sxx float32 [len(rows), n_freqs, n_frames]); bad frames are NaN."""
    window = min(int(window), x.n_samples)
    noverlap = int(window * overlap * 0.01)
    f, t, sxx = signal.spectrogram(x.data[rows], fs=x.fs, nperseg=window, noverlap=noverlap, axis=-1)
    sxx = sxx.astype(np.float32)
    mask = bad_frames(x, sxx.shape[-1], window, window - noverlap)
    if mask.any():
        sxx[..., mask] = np.nan
    return f, x.t0 + t, sxx


def compute_spectrogram(x: SignalData, rows: list[int], window: int, overlap: float, step: dict) -> SpectrogramData:
    f, t, sxx = spectrogram_rows(x, rows, window, overlap)
    names = [x.channel_names[r] for r in rows] if x.channel_names else []
    return SpectrogramData(freqs=f, times=t, sxx=sxx,
                           **dict(x.inherit(), channels=[x.channels[r] for r in rows], channel_names=names,
                                  history=list(x.history) + [step]))
