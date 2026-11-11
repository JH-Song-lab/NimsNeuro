"""Clustered spikes: SpikeData plus a label, PCA features and quality metrics per cluster."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .base import register_data_type
from .spikes import SpikeData


@register_data_type
@dataclass
class ClusterData(SpikeData):
    """labels (n_spikes,) cluster per spike (per channel, starting at 0; -1 = not clustered).
    features (n_spikes, n_pcs) PCA scores used for clustering (computed per channel).
    metrics  list of {"channel", "label", "n", "p2p", "iso", "lratio", "sil"}; after Spike Curation also
             "group" (good / mua / noise / unsorted: the unit's label), rate, ISI violations, SNR.
    """

    kind = "clusters"
    label = "Clusters"
    labels: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    features: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    metrics: list = field(default_factory=list)
    clustering: dict = field(default_factory=dict)  # parameters used

    def group_of(self, channel_id, label: int) -> str:
        """The unit's curation label: "good" / "mua" / "noise", or "unsorted" (not labelled, not curated)."""
        for m in self.metrics:
            if m.get("channel") == channel_id and int(m.get("label", -2)) == int(label):
                return str(m.get("group") or "unsorted")
        return "unsorted"

    def cluster_ids(self, channel_id) -> list[int]:
        m = self.mask(channel_id)
        return sorted(int(k) for k in np.unique(self.labels[m]) if k >= 0)

    def summary(self) -> dict:
        n_units = len(self.metrics)
        return {"type": self.label, "spikes": self.n_spikes, "clusters": n_units,
                "algorithm": self.clustering.get("algorithm", "-"),
                "channels": f"{len(self.counts())} / {self.n_channels} active"}

    def details(self) -> dict:
        d = super().details()
        d["clustering"] = self.clustering
        d["metrics"] = self.metrics
        return d

    def _arrays(self):
        return dict(self._spike_arrays(), labels=self.labels, features=self.features)

    def _meta(self):
        return dict(self._spike_meta(), metrics=self.metrics, clustering=self.clustering)
