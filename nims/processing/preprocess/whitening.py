"""Block: Whitening — decorrelate the channels (ZCA, as in Kilosort).

The channel covariance C is estimated on clean data (bad channels and bad intervals left out; long
recordings are thinned to at most 1 000 000 samples, after removing each channel's mean). The
whitening matrix is W = E · diag(1 / sqrt(d + ε)) · Eᵀ, with eigenvalues d and eigenvectors E of C,
and the output is W · (x - mean): every good channel then has unit variance and no correlation with
the others, while each output channel still mostly looks like its own input channel (ZCA, unlike
PCA, does not rotate the channels).

`Epsilon` is a fraction of the mean channel variance added to the eigenvalues: it stops weak,
noise-only directions from being amplified a lot (0 = exact whitening). The output is unitless
(standard deviations); bad channels are passed through unchanged. Use high-pass filtered data
(e.g. Frequency filter 300–6000 Hz for spikes).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nims.framework.core.params import param, to_dict
from nims.framework.core.registry import processor
from nims.framework.core.warnings import warn
from nims.framework.datatype import SignalData
from nims.framework.datatype.annotations import good_rows

from ._shared import CATEGORY, clean_samples

BLOCK_NAME = "Whitening"
MAX_FIT_SAMPLES = 1_000_000
CHUNK = 1 << 18


@dataclass
class WhiteningParams:
    epsilon: float = param(1e-6, label="Epsilon", min=0.0,
                           help="Regularization, as a fraction of the mean channel variance (0 = exact)")


def zca_matrix(X: np.ndarray, epsilon: float) -> np.ndarray:
    """ZCA whitening matrix of X (n_channels, n_samples), already mean-removed."""
    C = X @ X.T / X.shape[1]
    d, E = np.linalg.eigh(C)
    d = np.maximum(d, 0)
    eps = epsilon * float(np.mean(np.diag(C)))
    if eps == 0 and d.min() <= 1e-12 * max(d.max(), 1e-300):
        raise ValueError("Channels are linearly dependent (e.g. after re-referencing to the average): "
                         "set Epsilon above 0.")
    return (E / np.sqrt(d + eps)) @ E.T


@processor(BLOCK_NAME, inputs={"in": SignalData}, outputs={"out": SignalData}, params=WhiteningParams,
           category=CATEGORY)
def whitening(p: WhiteningParams, **inputs) -> SignalData:
    """ZCA whitening across the good channels (unit variance, decorrelated), computed on clean data."""
    x: SignalData = inputs["in"]
    rows = good_rows(x)
    if len(rows) < 2:
        raise ValueError("Whitening needs at least 2 good (not bad) channels.")
    idx = clean_samples(x, MAX_FIT_SAMPLES)
    if len(idx) < 2 * len(rows):
        raise ValueError(f"Only {len(idx)} clean samples for {len(rows)} channels: too few to estimate "
                         "the covariance.")
    X = np.asarray(x.data[np.ix_(rows, idx)], np.float64)
    mean = X.mean(axis=1)
    X -= mean[:, None]
    if np.any(X.std(axis=1) == 0):
        raise ValueError("A good channel is constant (flat): mark it bad before whitening.")
    W = zca_matrix(X, p.epsilon)
    cond = float(np.linalg.cond(W))
    if cond > 1e4:
        warn(f"Channels are strongly dependent (condition number {cond:.3g}): noise may be amplified; "
             "raise Epsilon.")
    y = np.array(x.data, dtype=np.float32, copy=True)
    for a in range(0, x.n_samples, CHUNK):
        y[rows, a:a + CHUNK] = (W @ (np.asarray(x.data[rows, a:a + CHUNK], np.float64) - mean[:, None]))
    step = {"op": BLOCK_NAME, **to_dict(p), "fit_samples": int(len(idx)), "channels_used": [x.channels[r] for r in rows]}
    return x.derive(y, step)
