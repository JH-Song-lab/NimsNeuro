"""Block: spectrogram (short-time Fourier power). Legacy UItest.spectrogram."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from nims.core.channels import select_rows
from nims.core.params import param, to_dict
from nims.core.registry import processor
from nims.data import SignalData, SpectrogramData


@dataclass
class SpectrogramParams:
    window: int = param(256, label="Window size (pts)", min=8, max=1_000_000)
    overlap: float = param(50.0, label="Overlap (%)", min=0.0, max=99.0)
    channels: str = param("all", label="Channels", help="Spectrograms are large: select few channels for long data")


@processor("Spectrogram", inputs={"in": SignalData}, outputs={"out": SpectrogramData},
           params=SpectrogramParams, category="Spectral")
def spectrogram(p: SpectrogramParams, **inputs) -> SpectrogramData:
    """scipy.signal.spectrogram per channel (nperseg = window, noverlap = window × overlap)."""
    x: SignalData = inputs["in"]
    rows = select_rows(x.channels, p.channels)
    window = min(p.window, x.n_samples)
    noverlap = int(window * p.overlap * 0.01)
    f, t, sxx = signal.spectrogram(x.data[rows], fs=x.fs, nperseg=window, noverlap=noverlap, axis=-1)
    names = [x.channel_names[r] for r in rows] if x.channel_names else []
    return SpectrogramData(freqs=f, times=x.t0 + t, sxx=sxx.astype(np.float32),
                           **dict(x.inherit(), channels=[x.channels[r] for r in rows], channel_names=names,
                                  history=list(x.history) + [{"op": "Spectrogram", **to_dict(p)}]))
