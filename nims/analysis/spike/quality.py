"""Feature: cluster quality metrics (legacy UItest isolation_distance / l_ratio, silhouette)."""
from __future__ import annotations

import numpy as np

# thresholds shown with the metrics in the legacy UI
RECOMMENDED = "Recommended: Isolation Distance > 20, L-ratio < 0.05, Silhouette > 0.7"


def _cluster_cov_inv(in_cluster):
    cov = np.atleast_2d(np.cov(in_cluster, rowvar=False))
    try:
        return np.linalg.inv(cov)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(cov)


def _mahalanobis_sq(points, mean, inv_cov):
    diff = points - mean
    return np.einsum("ij,jk,ik->i", diff, inv_cov, diff)


def isolation_distance(features, labels, k):
    """Harris et al. 2001. D² of the n_c-th closest 'noise' spike to cluster k's centroid."""
    in_cluster = features[labels == k]
    out_cluster = features[labels != k]
    n_c = len(in_cluster)
    if n_c < 2 or len(out_cluster) < n_c:
        return float("nan")
    inv_cov = _cluster_cov_inv(in_cluster)
    d2 = _mahalanobis_sq(out_cluster, in_cluster.mean(axis=0), inv_cov)
    return float(np.sort(d2)[n_c - 1])


def l_ratio(features, labels, k):
    """Schmitzer-Torbert et al. 2005."""
    from scipy.stats import chi2
    in_cluster = features[labels == k]
    out_cluster = features[labels != k]
    n_c = len(in_cluster)
    if n_c < 2 or len(out_cluster) == 0:
        return float("nan")
    inv_cov = _cluster_cov_inv(in_cluster)
    d2 = _mahalanobis_sq(out_cluster, in_cluster.mean(axis=0), inv_cov)
    dof = features.shape[1]
    return float(np.sum(1 - chi2.cdf(d2, dof)) / n_c)


def silhouette_per_spike(features, labels) -> np.ndarray:
    """sklearn silhouette_samples; NaN when it is undefined (one cluster, or one spike per cluster)."""
    n_labels = len(np.unique(labels))
    if n_labels < 2 or n_labels > len(labels) - 1:
        return np.full(len(labels), float("nan"))
    from sklearn.metrics import silhouette_samples
    return silhouette_samples(features, labels)
