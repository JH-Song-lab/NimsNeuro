"""Continuous multichannel recording."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .base import format_duration, register_data_type
from .channel_data import ChannelData


@register_data_type
@dataclass
class SignalData(ChannelData):
    """data shape: (n_channels, n_samples), usually in µV.

    event_times / event_labels: events stored in the recording itself (trigger / digital inputs,
    stimulation onsets, file annotations), absolute seconds. They travel with the data through every
    block (derive() copies them); the Events block ("From recording") turns them into EventData."""

    kind = "signal"
    label = "Continuous"
    data: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), np.float32))
    t0: float = 0.0
    event_times: np.ndarray = field(default_factory=lambda: np.zeros(0))
    event_labels: list = field(default_factory=list)

    @property
    def n_samples(self) -> int:
        return self.data.shape[1] if self.data.ndim == 2 else 0

    @property
    def duration(self) -> float:
        return self.n_samples / self.fs if self.fs else 0.0

    def time(self) -> np.ndarray:
        return self.t0 + np.arange(self.n_samples) / self.fs

    @property
    def n_events(self) -> int:
        return len(self.event_times)

    def summary(self) -> dict:
        out = {"type": self.label, "format": self.source.get("format", "-"), "channels": self.n_channels,
               "length": format_duration(self.duration), "fs": f"{self.fs:g} Hz", **self.annotation_summary()}
        if self.n_events:
            out["events"] = self.n_events
        return out

    def details(self) -> dict:
        d = self._common_details()
        size = f"{self.data.nbytes / 1e6:.1f} MB"
        d.update(samples=self.n_samples, t0=self.t0, dtype=str(self.data.dtype),
                 memory=size if isinstance(self.data, np.ndarray) else f"in the file ({size} when read)")
        return self._tail_details(d)

    def _arrays(self):
        return {"data": self.data, "event_times": np.asarray(self.event_times, dtype=np.float64)}

    def _meta(self):
        return dict(self._common_meta(), t0=self.t0, event_labels=[str(s) for s in self.event_labels])

    @classmethod
    def _from_saved(cls, arrays, meta):
        return cls(data=arrays["data"], event_times=arrays.get("event_times", np.zeros(0)), **meta)
