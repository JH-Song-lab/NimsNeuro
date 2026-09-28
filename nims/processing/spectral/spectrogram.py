"""Block: spectrogram (short-time Fourier power). Legacy UItest.spectrogram.

Annotation aware: time frames whose window overlaps a bad interval are set to NaN (shown blank).
Without annotations the result is exactly scipy.signal.spectrogram (legacy).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from nims.core.channels import select_rows
from nims.core.params import param, to_dict
from nims.core.registry import processor
from nims.data import SignalData, SpectrogramData
from nims.data.annotations import good_mask


@dataclass
class SpectrogramParams:
    window: int = param(256, label="Window size (pts)", min=8, max=1_000_000)
    overlap: float = param(50.0, label="Overlap (%)", min=0.0, max=99.0)
    channels: str = param("all", label="Channels", help="Spectrograms are large: select few channels for long data")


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


@processor("Spectrogram", inputs={"in": SignalData}, outputs={"out": SpectrogramData},
           params=SpectrogramParams, category="Spectral")
def spectrogram(p: SpectrogramParams, **inputs) -> SpectrogramData:
    """scipy.signal.spectrogram per channel (nperseg = window, noverlap = window × overlap).
    Frames overlapping a bad interval are NaN."""
    x: SignalData = inputs["in"]
    rows = select_rows(x.channels, p.channels)
    return compute_spectrogram(x, rows, p.window, p.overlap, {"op": "Spectrogram", **to_dict(p)})
