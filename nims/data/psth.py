"""Peri-event spikes (output of the PSTH block): spike times of each unit relative to each event.

Holds the raster itself (one entry per spike that falls in a trial window) so a scope can draw the
raster and re-bin the histogram; the counts per bin are also in the PSTH block's table output.

    p.units                     ["5", "7/0", …] unit names ("channel" or "channel/cluster")
    p.spike_unit/trial/time     flat arrays: unit index, trial index, time from the event onset (s)
    p.trial_labels              event label of each trial (trial = one event)
    p.histogram(u, labels)      (counts per bin summed over the chosen trials, number of trials)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .base import DataObject, register_data_type, to_jsonable


@register_data_type
@dataclass
class PsthData(DataObject):
    kind = "psth"
    label = "PSTH"
    units: list = field(default_factory=list)
    unit_channel: list = field(default_factory=list)
    unit_cluster: list = field(default_factory=list)     # -1 = every spike of the channel
    bin_edges: np.ndarray = field(default_factory=lambda: np.zeros(0))   # seconds from the onset
    trial_times: np.ndarray = field(default_factory=lambda: np.zeros(0))  # absolute event times
    trial_labels: list = field(default_factory=list)
    spike_unit: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))
    spike_trial: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))
    spike_time: np.ndarray = field(default_factory=lambda: np.zeros(0))
    source: dict = field(default_factory=dict)
    history: list = field(default_factory=list)

    def __post_init__(self):
        self.bin_edges = np.asarray(self.bin_edges, np.float64).ravel()
        self.trial_times = np.asarray(self.trial_times, np.float64).ravel()
        self.spike_unit = np.asarray(self.spike_unit, np.int32).ravel()
        self.spike_trial = np.asarray(self.spike_trial, np.int32).ravel()
        self.spike_time = np.asarray(self.spike_time, np.float64).ravel()
        self.units = [str(u) for u in self.units]
        self.trial_labels = [str(s) for s in self.trial_labels]

    @property
    def n_units(self) -> int:
        return len(self.units)

    @property
    def n_trials(self) -> int:
        return len(self.trial_times)

    @property
    def bin_size(self) -> float:
        return float(self.bin_edges[1] - self.bin_edges[0]) if len(self.bin_edges) > 1 else 0.0

    def labels(self) -> list[str]:
        return list(dict.fromkeys(self.trial_labels))

    def trials_of(self, labels=None) -> np.ndarray:
        """Trial indices whose label is in `labels` (None / empty = every trial)."""
        if not labels:
            return np.arange(self.n_trials)
        wanted = {str(s) for s in labels}
        return np.array([i for i, s in enumerate(self.trial_labels) if s in wanted], dtype=int)

    def spikes_of(self, unit: int, labels=None) -> tuple[np.ndarray, np.ndarray]:
        """(trial index, time from onset) of the spikes of unit `unit` in the chosen trials."""
        m = self.spike_unit == unit
        if labels:
            m &= np.isin(self.spike_trial, self.trials_of(labels))
        return self.spike_trial[m], self.spike_time[m]

    def histogram(self, unit: int, labels=None) -> tuple[np.ndarray, int]:
        """(spike count per bin summed over the chosen trials, number of trials)."""
        _, t = self.spikes_of(unit, labels)
        counts = np.histogram(t, self.bin_edges)[0] if len(self.bin_edges) > 1 else np.zeros(0, int)
        return counts, len(self.trials_of(labels))

    def rate(self, unit: int, labels=None) -> np.ndarray:
        """Mean firing rate per bin (Hz)."""
        counts, n = self.histogram(unit, labels)
        return counts / (n * self.bin_size) if n and self.bin_size else counts * 0.0

    def summary(self) -> dict:
        out = {"type": self.label, "units": self.n_units, "trials": self.n_trials}
        if len(self.bin_edges) > 1:
            out["window"] = f"{self.bin_edges[0]:g} … {self.bin_edges[-1]:g} s"
            out["bin"] = f"{self.bin_size * 1e3:g} ms"
        named = [s for s in self.labels() if s]
        if named:
            out["labels"] = ", ".join(named[:4]) + (" …" if len(named) > 4 else "")
        return out

    def details(self) -> dict:
        d = dict(self.summary(), name=self.source.get("name", "-"))
        d["spikes in windows"] = int(len(self.spike_time))
        d["units list"] = self.units[:200]
        if self.history:
            d["history"] = self.history
        return d

    def _arrays(self):
        return {"bin_edges": self.bin_edges, "trial_times": self.trial_times, "spike_unit": self.spike_unit,
                "spike_trial": self.spike_trial, "spike_time": self.spike_time}

    def _meta(self):
        return dict(units=list(self.units), unit_channel=to_jsonable(list(self.unit_channel), 10 ** 9),
                    unit_cluster=[int(c) for c in self.unit_cluster], trial_labels=list(self.trial_labels),
                    source=to_jsonable(self.source), history=self.history)

    @classmethod
    def _from_saved(cls, arrays, meta):
        return cls(**arrays, **meta)
