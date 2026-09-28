"""Continuous multichannel recording."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .base import format_duration, register_data_type
from .channel_data import ChannelData


@register_data_type
@dataclass
class SignalData(ChannelData):
    """data shape: (n_channels, n_samples), usually in µV."""

    kind = "signal"
    label = "Continuous"
    data: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), np.float32))
    t0: float = 0.0

    @property
    def n_samples(self) -> int:
        return self.data.shape[1] if self.data.ndim == 2 else 0

    @property
    def duration(self) -> float:
        return self.n_samples / self.fs if self.fs else 0.0

    def time(self) -> np.ndarray:
        return self.t0 + np.arange(self.n_samples) / self.fs

    def summary(self) -> dict:
        return {"type": self.label, "format": self.source.get("format", "-"), "channels": self.n_channels,
                "length": format_duration(self.duration), "fs": f"{self.fs:g} Hz", **self.annotation_summary()}

    def details(self) -> dict:
        d = self._common_details()
        d.update(samples=self.n_samples, t0=self.t0, dtype=str(self.data.dtype),
                 memory=f"{self.data.nbytes / 1e6:.1f} MB")
        return self._tail_details(d)

    def _arrays(self):
        return {"data": self.data}

    def _meta(self):
        return dict(self._common_meta(), t0=self.t0)

    @classmethod
    def _from_saved(cls, arrays, meta):
        return cls(data=arrays["data"], **meta)
