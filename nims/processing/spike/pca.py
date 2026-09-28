"""Feature: PCA scores of spike waveforms by SVD (legacy clustering step)."""
from __future__ import annotations

import numpy as np


def pca_scores(waveforms: np.ndarray, n_components: int = 2) -> np.ndarray:
    """Center the waveforms and project them on the first principal components (U·S)."""
    X = np.asarray(waveforms, dtype=np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    k = min(n_components, len(S))
    scores = U[:, :k] * S[:k]
    if k < n_components:  # fewer spikes than components: pad with zeros
        scores = np.hstack([scores, np.zeros((len(X), n_components - k))])
    return scores
