"""Time–frequency power per channel (Spectral analysis "spectrogram" output, Spectrogram analysis).

    sxx    (n_channels, n_freqs, n_times) linear power; NaN = time frame over a bad interval
    freqs  Hz, increasing; evenly spaced for STFT / multitaper, may be log-spaced for wavelets
    times  absolute seconds (frame / bin centres)
    method "STFT" (default, also for files saved before the method existed), "Morlet wavelet" or
           "Multitaper". STFT and multitaper are power spectral densities (signal units²/Hz);
           wavelet power is in signal units² (a sine of amplitude A gives A²).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .base import register_data_type
from .channel_data import ChannelData


@register_data_type
@dataclass
class SpectrogramData(ChannelData):
    """sxx shape: (n_channels, n_freqs, n_times), linear power. times are absolute seconds."""

    kind = "spectrogram"
    label = "Spectrogram"
    freqs: np.ndarray = field(default_factory=lambda: np.zeros(0))
    times: np.ndarray = field(default_factory=lambda: np.zeros(0))
    sxx: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0), np.float32))
    method: str = "STFT"

    def summary(self) -> dict:
        return {"type": self.label, "channels": self.n_channels,
                "method": self.method,
                "freqs": f"{self.freqs[0]:.3g}–{self.freqs[-1]:g} Hz ({len(self.freqs)})" if len(self.freqs) else "-",
                "frames": len(self.times),
                "span": f"{self.times[0]:.2f}–{self.times[-1]:.2f} s" if len(self.times) else "-"}

    def details(self) -> dict:
        d = self._common_details()
        d["memory"] = f"{self.sxx.nbytes / 1e6:.1f} MB"
        return self._tail_details(d)

    def _arrays(self):
        return {"freqs": self.freqs, "times": self.times, "sxx": self.sxx}

    def _meta(self):
        return dict(self._common_meta(), method=self.method)

    @classmethod
    def _from_saved(cls, arrays, meta):
        return cls(freqs=arrays["freqs"], times=arrays["times"], sxx=arrays["sxx"], **meta)
