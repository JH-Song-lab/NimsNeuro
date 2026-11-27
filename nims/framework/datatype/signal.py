"""Continuous multichannel recording."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .base import format_duration, register_data_type
from .channel_data import ChannelData
from .events import EventData

# meta keys of the recording events' name tables in a saved signal (writers that store events their own way
# drop them from the NIMS metadata)
EVENT_META = ("event_label_names", "event_kind_names", "event_channel_ids")


@register_data_type
@dataclass
class SignalData(ChannelData):
    """data shape: (n_channels, n_samples), usually in µV.

    events: the events stored in the recording itself (trigger / digital inputs, stimulation onsets, key
    presses, file annotations), absolute seconds. Like bad_intervals they travel with the data through
    every block (derive() keeps them), and blocks that change the time axis change them the same way.
    The Events block ("From recording") gives them as their own Events output."""

    kind = "signal"
    label = "Continuous"
    data: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), np.float32))
    t0: float = 0.0
    events: EventData = field(default_factory=EventData)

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
        return self.events.n_events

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

    exact_meta = EVENT_META

    def _arrays(self):
        ev = self.events
        return {"data": self.data, "event_times": ev.times, "event_durations": ev.durations,
                "event_label_codes": ev.label_codes, "event_kind_codes": ev.kind_codes,
                "event_channel_codes": ev.channel_codes}

    def _meta(self):
        return dict(self._common_meta(), t0=self.t0, event_label_names=list(self.events.label_names),
                    event_kind_names=list(self.events.kind_names), event_channel_ids=list(self.events.channel_ids))

    @classmethod
    def _from_saved(cls, arrays, meta):
        meta = dict(meta)
        times = arrays.get("event_times", np.zeros(0))
        names = {k: meta.pop(k, None) for k in EVENT_META}
        labels = meta.pop("event_labels", None)  # saved before 2026-11-27: labels as a list
        if "event_label_codes" in arrays:
            n = len(np.ravel(times))
            events = EventData(times, durations=arrays.get("event_durations"),
                               label_codes=arrays["event_label_codes"], label_names=names["event_label_names"] or [""],
                               kind_codes=arrays.get("event_kind_codes", np.zeros(n, np.uint8)),
                               kind_names=names["event_kind_names"] or [""],
                               channel_codes=arrays.get("event_channel_codes", np.full(n, -1, np.int16)),
                               channel_ids=names["event_channel_ids"] or [])
        else:
            events = EventData(times, labels=labels)
        return cls(data=arrays["data"], events=events, **meta)
