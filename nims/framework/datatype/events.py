"""Events: time points (stimuli, triggers, behaviour marks) with a label each."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .base import DataObject, register_data_type, to_jsonable


@register_data_type
@dataclass
class EventData(DataObject):
    """times: absolute seconds (same clock as SignalData.time()), sorted; labels: one text per event;
    durations: seconds (0 = a point event)."""

    kind = "events"
    label = "Events"
    times: np.ndarray = field(default_factory=lambda: np.zeros(0))
    labels: list = field(default_factory=list)
    durations: np.ndarray = field(default_factory=lambda: np.zeros(0))
    source: dict = field(default_factory=dict)
    history: list = field(default_factory=list)

    def __post_init__(self):
        self.times = np.asarray(self.times, dtype=np.float64).ravel()
        n = len(self.times)
        self.labels = [str(s) for s in self.labels] if len(self.labels) == n else [""] * n
        d = np.asarray(self.durations, dtype=np.float64).ravel()
        self.durations = d if len(d) == n else np.zeros(n)
        order = np.argsort(self.times, kind="stable")
        if n and np.any(order != np.arange(n)):
            self.times, self.durations = self.times[order], self.durations[order]
            self.labels = [self.labels[i] for i in order]

    @property
    def n_events(self) -> int:
        return len(self.times)

    def label_counts(self) -> dict[str, int]:
        return dict(Counter(self.labels))

    def select(self, labels) -> np.ndarray:
        """Indices of the events whose label is in `labels` (empty / None = every event)."""
        if not labels:
            return np.arange(self.n_events)
        wanted = {str(s) for s in labels}
        return np.array([i for i, s in enumerate(self.labels) if s in wanted], dtype=int)

    def summary(self) -> dict:
        counts = self.label_counts()
        out = {"type": self.label, "events": self.n_events}
        if self.n_events:
            out["span"] = f"{self.times[0]:.3f}–{self.times[-1]:.3f} s"
        named = {k: v for k, v in counts.items() if k}
        if named:
            text = ", ".join(f"{k}×{v}" for k, v in list(named.items())[:4])
            out["labels"] = text + (" …" if len(named) > 4 else "")
        return out

    def details(self) -> dict:
        d = dict(self.summary(), name=self.source.get("name", "-"))
        d["label counts"] = self.label_counts()
        d["first events"] = [[round(float(t), 6), s] for t, s in zip(self.times[:50], self.labels[:50])]
        if self.history:
            d["history"] = self.history
        return d

    def _arrays(self):
        return {"times": self.times, "durations": self.durations}

    def _meta(self):
        return dict(labels=list(self.labels), source=to_jsonable(self.source), history=self.history)

    @classmethod
    def _from_saved(cls, arrays, meta):
        return cls(times=arrays["times"], durations=arrays.get("durations", np.zeros(0)), **meta)
