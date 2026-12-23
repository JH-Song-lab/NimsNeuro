"""Detected spikes: one waveform snippet per spike, from any channel."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .base import register_data_type
from .channel_data import ChannelData


@register_data_type
@dataclass
class SpikeData(ChannelData):
    """Flat per-spike arrays (all channels together).

    waveforms   (n_spikes, pre + post) snippets, peak at index `pre`
    spike_channel (n_spikes,) channel id of each spike
    peak_index  (n_spikes,) sample index of the peak in the source signal
    """

    kind = "spikes"
    label = "Spikes"
    waveforms: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), np.float32))
    spike_channel: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    peak_index: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    pre: int = 0
    post: int = 0
    t0: float = 0.0
    detection: dict = field(default_factory=dict)  # parameters used

    @property
    def n_spikes(self) -> int:
        return len(self.spike_channel)

    @property
    def peak_times(self) -> np.ndarray:
        return self.t0 + self.peak_index / self.fs

    @property
    def has_waveforms(self) -> bool:
        """The spikes come with waveforms. Spike times only (e.g. a units table read from a file) have none:
        blocks and windows that need the spike shapes say so instead of drawing or computing them."""
        return self.waveforms.ndim == 2 and self.waveforms.shape[1] > 0

    def waveform_time(self) -> np.ndarray:
        """Time axis of a snippet in seconds, 0 at the peak."""
        return (np.arange(self.pre + self.post) - self.pre) / self.fs

    def mask(self, channel_id) -> np.ndarray:
        return self.spike_channel == channel_id

    def counts(self) -> dict:
        ids, n = np.unique(self.spike_channel, return_counts=True)
        return {(i.item() if isinstance(i, np.generic) else i): int(k)   # channel ids as they are (numbers or text)
                for i, k in zip(ids, n)}

    def summary(self) -> dict:
        active = len(self.counts())
        return {"type": self.label, "spikes": self.n_spikes, "channels": f"{active} / {self.n_channels} active",
                "window": f"-{self.pre / self.fs * 1e3:g}…+{self.post / self.fs * 1e3:g} ms",
                "mode": self.detection.get("mode", "-")}

    def details(self) -> dict:
        d = self._common_details()
        d["detection"] = self.detection
        d["spikes per channel"] = {str(k): v for k, v in self.counts().items()}
        return self._tail_details(d)

    def _spike_arrays(self):
        return {"waveforms": self.waveforms, "spike_channel": self.spike_channel, "peak_index": self.peak_index}

    def _arrays(self):
        return self._spike_arrays()

    def _spike_meta(self):
        return dict(self._common_meta(), pre=self.pre, post=self.post, t0=self.t0, detection=self.detection)

    def _meta(self):
        return self._spike_meta()

    @classmethod
    def _from_saved(cls, arrays, meta):
        return cls(**arrays, **meta)

    def spike_fields(self) -> dict:
        """Constructor kwargs to build a derived spike object (e.g. ClusterData)."""
        return dict(self.inherit(), waveforms=self.waveforms, spike_channel=self.spike_channel,
                    peak_index=self.peak_index, pre=self.pre, post=self.post, t0=self.t0,
                    detection=self.detection)
