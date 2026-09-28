"""Power spectral density per channel (output of the PSD block)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .base import register_data_type
from .channel_data import ChannelData


@register_data_type
@dataclass
class SpectrumData(ChannelData):
    """psd shape: (n_channels, n_freqs), linear power (µV²/Hz). When `averaged`, one row = channel mean."""

    kind = "spectrum"
    label = "Spectrum"
    freqs: np.ndarray = field(default_factory=lambda: np.zeros(0))
    psd: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    averaged: bool = False

    def summary(self) -> dict:
        df = self.freqs[1] - self.freqs[0] if len(self.freqs) > 1 else 0
        return {"type": self.label, "rows": "mean of channels" if self.averaged else self.n_channels,
                "freqs": f"0–{self.freqs[-1]:g} Hz" if len(self.freqs) else "-", "resolution": f"{df:g} Hz"}

    def details(self) -> dict:
        return self._tail_details(self._common_details())

    def _arrays(self):
        return {"freqs": self.freqs, "psd": self.psd}

    def _meta(self):
        return dict(self._common_meta(), averaged=self.averaged)

    @classmethod
    def _from_saved(cls, arrays, meta):
        return cls(freqs=arrays["freqs"], psd=arrays["psd"], **meta)
