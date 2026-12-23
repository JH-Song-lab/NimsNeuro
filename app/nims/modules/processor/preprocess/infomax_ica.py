"""Block: Extended Infomax ICA — split the channels into independent components, learned from every clean sample,
and remove some of them.

For separating a small recording as well as possible: unlike "FastICA artifact removal" (which learns from at most
200 000 clean samples), it learns from every clean sample of the good channels (bad channels and bad intervals are
left out). The signal is whitened by PCA (to Components dimensions), then extended Infomax (MNE, Lee, Girolami &
Sejnowski 1999) finds the components; extended Infomax also separates sub-Gaussian sources (e.g. line noise) and is
the algorithm ICLabel was trained on. The fit is deterministic (fixed random seed). Components are numbered by
size: IC1 explains the most variance. Slower than FastICA, and the whole signal is held in memory (a recording
too large for it is stopped before the Run by the memory check).

Outputs (out, sources, labels), which components are removed (ticked in the window, correlation with a reference
channel, Classify components: electrode rules or ICLabel) and the window are the same as FastICA artifact
removal's (nims/modlib/internal/preprocess/ica_common.py, nims/modlib/internal/windows/ica_components.py).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nims.api import SignalData, param, processor
from nims.modlib.internal.preprocess import ica_common as common

BLOCK_NAME = "Extended Infomax ICA"
SEED = 0


@dataclass
class InfomaxParams(common.IcaCommonParams):
    max_iter: int = param(500, label="Max iterations", min=10, max=100000,
                          help="Infomax stops earlier when the components stop changing")


def fit_infomax(X: np.ndarray, k: int, max_iter: int):
    """PCA whitening to k dimensions, then extended Infomax on X (n_samples, n_channels). Returns (unmixing W,
    mixing A, mean) of unit-variance sources, sorted by size."""
    from mne.preprocessing import infomax
    if k < 2:
        raise ValueError("Extended Infomax needs at least 2 components.")   # MNE's step size divides by log(k²)
    mean = X.mean(axis=0)
    Xc = X - mean
    evals, evecs = np.linalg.eigh(Xc.T @ Xc / max(1, len(Xc) - 1))
    order = np.argsort(evals)[::-1][:k]
    evals, evecs = evals[order], evecs[:, order]
    # run_ica keeps k within the independent signals (counted on the correlations: a channel far larger than the
    # others, e.g. a TTL in µV, leaves the others tiny eigenvalues here but they are real); this only guards 0
    if not evals[-1] > 0:
        raise ValueError(f"The good channels hold fewer than {k} independent signals (some are copies or sums "
                         "of others, e.g. after re-referencing): use fewer components.")
    P = (evecs / np.sqrt(evals)).T                      # whitening (k, n_channels)
    # no convergence warning: MNE's infomax reports max_iter as its step count also when it stopped because the
    # weights stopped changing, so a fit that converged cannot be told from one that ran out of iterations
    U = infomax(Xc @ P.T, extended=True, max_iter=max_iter, rng=SEED, verbose=False)
    W = U @ P
    W = W / (W @ Xc.T).std(axis=1)[:, None]             # unit-variance sources
    return (*common.by_size(W, np.linalg.pinv(W)), mean)


def memory(p: InfomaxParams, inputs) -> int:
    x = inputs.get("in")
    size = x.n_channels * x.n_samples * 4
    return 4 * size * 2 + 4 * size        # the fit in float64 (data, centred, whitened, Infomax), out, sources


@processor(BLOCK_NAME, inputs={"in": SignalData}, outputs={"out": SignalData, "sources": SignalData},
           params=InfomaxParams, window=BLOCK_NAME, outputs_fn=common.outputs_for, memory=memory)
def infomax_ica(p: InfomaxParams, **inputs) -> dict:
    """Extended Infomax ICA on every clean sample: remove chosen, reference-correlated or classified components;
    also outputs the components (and their classes)."""
    return common.run_ica(p, inputs["in"], lambda X, k: fit_infomax(X, k, p.max_iter), BLOCK_NAME, common.ALL,
                          in_file_ok=False, step_extra={"algorithm": "extended Infomax (MNE)"},
                          fit_key=("Extended Infomax", int(p.max_iter)))
