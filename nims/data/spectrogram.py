"""Time–frequency power per channel (output of the Spectrogram block)."""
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

    def summary(self) -> dict:
        return {"type": self.label, "channels": self.n_channels,
                "freqs": f"0–{self.freqs[-1]:g} Hz" if len(self.freqs) else "-",
                "frames": len(self.times),
                "span": f"{self.times[0]:.2f}–{self.times[-1]:.2f} s" if len(self.times) else "-"}

    def details(self) -> dict:
        d = self._common_details()
        d["memory"] = f"{self.sxx.nbytes / 1e6:.1f} MB"
        return self._tail_details(d)

    def _arrays(self):
        return {"freqs": self.freqs, "times": self.times, "sxx": self.sxx}

    def _meta(self):
        return self._common_meta()

    @classmethod
    def _from_saved(cls, arrays, meta):
        return cls(freqs=arrays["freqs"], times=arrays["times"], sxx=arrays["sxx"], **meta)
