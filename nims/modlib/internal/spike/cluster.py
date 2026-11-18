"""Analysis: spike sorting per channel (PCA + KMeans/GMM/Isosplit) with quality metrics, used by Spike Clustering.

Legacy UItest.pushButton_runClustering_pressed, applied to every channel instead of only
the selected one.

Artifact annotations are respected: spikes on channels in s.bad_channels or with their peak inside
s.bad_intervals are left unclustered (label -1). Without annotations nothing changes.
"""
from __future__ import annotations


import numpy as np

from nims.framework.datatype import ClusterData, SpikeData
from nims.framework.datatype.annotations import in_bad_intervals

from nims.modlib.internal.spike.pca import pca_scores
from nims.modlib.internal.spike.quality import isolation_distance, l_ratio
from nims.modlib.internal.spike.silhouette import cluster_silhouettes


def cluster_labels(pcs: np.ndarray, algorithm: str, n_clusters: int) -> np.ndarray:
    if algorithm == "Isosplit":
        try:
            from isosplit6 import isosplit6
        except ImportError as e:
            raise ImportError("Isosplit needs the 'isosplit6' package (pip install isosplit6).") from e
        labels = np.asarray(isosplit6(pcs))
    else:
        n = max(1, min(n_clusters, len(pcs)))
        if algorithm == "GMM":
            from sklearn.mixture import GaussianMixture
            labels = GaussianMixture(n_components=n, random_state=0).fit_predict(pcs)
        else:
            from sklearn.cluster import KMeans
            labels = KMeans(n_clusters=n, n_init=10, random_state=0).fit_predict(pcs)
    return np.unique(labels, return_inverse=True)[1]  # 0..k-1


def cluster_channel(waveforms: np.ndarray, algorithm: str, n_clusters: int, n_pcs: int,
                    silhouette: bool = True):
    """Cluster one channel's spikes (at least 2). Returns (labels 0..k-1, PCA scores, metric rows
    {"label", "n", "p2p", "iso", "lratio", "sil"} — the caller adds the channel).
    silhouette=False leaves "sil" as None (computed later, when it is looked at)."""
    X = np.asarray(waveforms, dtype=np.float64)
    pcs = pca_scores(X, n_pcs)
    lab = cluster_labels(pcs, algorithm, n_clusters)
    sil = cluster_silhouettes(pcs, lab) if silhouette else {}
    rows = []
    for k in sorted(set(lab.tolist())):
        m = lab == k
        mean_wave = X[m].mean(axis=0)
        rows.append(dict(label=int(k), n=int(m.sum()), p2p=round(float(mean_wave.max() - mean_wave.min()), 2),
                         iso=isolation_distance(pcs, lab, k), lratio=l_ratio(pcs, lab, k),
                         sil=sil.get(int(k)) if silhouette else None))
    return lab, pcs, rows


def cluster_spikes(s: SpikeData, algorithm: str = "KMeans", n_clusters: int = 3, n_pcs: int = 2,
                   channels=None, clustering: dict | None = None, op: str = "Spike Cluster") -> ClusterData:
    """Cluster each channel's spikes (channels=None: every channel with spikes)."""
    wanted = set(s.channels) if channels is None else set(channels)
    wanted -= set(s.bad_channels)
    usable = ~in_bad_intervals(s, s.peak_times) if s.bad_intervals else np.ones(s.n_spikes, bool)
    labels = np.full(s.n_spikes, -1, np.int64)
    features = np.zeros((s.n_spikes, n_pcs))
    metrics = []
    for ch in sorted(set(s.spike_channel.tolist()) & wanted, key=lambda c: s.channels.index(c)):
        idx = np.flatnonzero((s.spike_channel == ch) & usable)
        if len(idx) < 2:
            continue
        lab, pcs, rows = cluster_channel(s.waveforms[idx], algorithm, n_clusters, n_pcs)
        labels[idx] = lab
        features[idx] = pcs
        metrics.extend(dict(channel=ch, **r) for r in rows)
    if clustering is None:
        clustering = dict(algorithm=algorithm, n_clusters=n_clusters, n_pcs=n_pcs)
    fields = s.spike_fields()
    fields["history"] = list(s.history) + [{"op": op, **clustering}]
    return ClusterData(labels=labels, features=features, metrics=metrics, clustering=clustering, **fields)
