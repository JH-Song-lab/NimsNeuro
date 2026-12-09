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

A long signal still in its file (LazyArray, large recordings): only the samples the covariance is estimated on
are read (the same ones), and the output is a ComputedArray whose parts are whitened when read, CHUNK samples at a
time exactly as the whole computation does, so the result is the same bit for bit.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nims.api import ComputedArray, LazyArray, SignalData, good_rows, param, processor, to_dict, warn
from nims.modlib.internal.preprocess.shared import clean_samples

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


def whiten_part(x, out_rows, a: int, b: int, rows, W, mean) -> np.ndarray:
    """Samples a..b of the whitened signal (out_rows: None = all) — ComputedArray's compute function. Works on
    whole CHUNKs, as the whole computation does."""
    parts = []
    for c0 in range(a // CHUNK * CHUNK, b, CHUNK):
        c1 = min(x.shape[1], c0 + CHUNK)
        y = x.read(None, c0, c1)
        y[rows, :] = (W @ (np.asarray(y[rows, :], np.float64) - mean[:, None]))
        parts.append(y[:, max(a, c0) - c0:min(b, c1) - c0])
    y = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)
    return y if out_rows is None else y[np.asarray(out_rows, np.int64)]


def memory(p: WhiteningParams, inputs) -> int:
    x = inputs.get("in")
    size = x.n_channels * x.n_samples * 4
    if not isinstance(x.data, LazyArray):
        return 8 * size   # float64 copies, the whitened result
    fit = x.n_channels * min(x.n_samples, MAX_FIT_SAMPLES) * 8
    return 2 * fit + 2 * x.n_channels * min(CHUNK, x.n_samples) * 8


@processor(BLOCK_NAME, inputs={"in": SignalData}, outputs={"out": SignalData}, params=WhiteningParams,
           stream="two_pass", memory=memory)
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
    step = {"op": BLOCK_NAME, **to_dict(p), "fit_samples": int(len(idx)), "channels_used": [x.channels[r] for r in rows]}
    if isinstance(x.data, LazyArray):   # long signal: parts whitened when read
        params = {"rows": list(rows), "W": W, "mean": mean}
        return x.derive(ComputedArray(x.data, whiten_part, x.data.shape, params, chunk=CHUNK, name=BLOCK_NAME), step,
                        unit="a.u.", channel_units={})
    y = np.array(x.data, dtype=np.float32, copy=True)
    for a in range(0, x.n_samples, CHUNK):
        y[rows, a:a + CHUNK] = (W @ (np.asarray(x.data[rows, a:a + CHUNK], np.float64) - mean[:, None]))
    return x.derive(y, step, unit="a.u.", channel_units={})   # whitened: no unit left
