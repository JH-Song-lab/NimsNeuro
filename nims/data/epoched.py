"""Epoched recording (trials / fixed windows)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .base import format_duration, register_data_type
from .channel_data import ChannelData


@register_data_type
@dataclass
class EpochedData(ChannelData):
    """data shape: (n_epochs, n_channels, n_samples_per_epoch)."""

    kind = "epoched"
    label = "Epoched"
    data: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0), np.float32))
    epoch_onsets: np.ndarray = field(default_factory=lambda: np.zeros(0))  # seconds
    t_pre: float = 0.0  # seconds before onset included in each epoch

    @property
    def n_epochs(self) -> int:
        return self.data.shape[0]

    @property
    def epoch_length(self) -> float:
        return self.data.shape[2] / self.fs if self.fs and self.data.ndim == 3 else 0.0

    def summary(self) -> dict:
        return {"type": self.label, "format": self.source.get("format", "-"), "channels": self.n_channels,
                "epochs": self.n_epochs, "epoch len": format_duration(self.epoch_length), "fs": f"{self.fs:g} Hz"}

    def details(self) -> dict:
        d = self._common_details()
        d.update(t_pre=self.t_pre, dtype=str(self.data.dtype), memory=f"{self.data.nbytes / 1e6:.1f} MB")
        return self._tail_details(d)

    def _arrays(self):
        return {"data": self.data, "epoch_onsets": np.asarray(self.epoch_onsets)}

    def _meta(self):
        return dict(self._common_meta(), t_pre=self.t_pre)

    @classmethod
    def _from_saved(cls, arrays, meta):
        return cls(data=arrays["data"], epoch_onsets=arrays["epoch_onsets"], **meta)
