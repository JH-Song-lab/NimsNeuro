"""Block: FastICA artifact removal — split the channels into independent components and remove some of them.

FastICA (scikit-learn) is fitted on the good channels and on clean samples only (bad channels and
bad intervals are left out). It learns from a sample of the recording, not from every sample: at most
200 000 clean samples spread evenly over it (MAX_FIT_SAMPLES); the components found are then applied to the
whole recording. The fit is deterministic (fixed random seed). Components are numbered by size: IC1 explains
the most variance.

Outputs
  * out: the signal with the removed components subtracted from the good channels (bad channels are
    passed through unchanged). Only the removed components are subtracted, so nothing else is lost
    even when fewer components than channels are used.
  * sources: the component time courses (channels 1..n named IC1..ICn, unit variance), to look at in
    a view and decide which ones to remove.
  * labels (with Classify components on): one row per component with its class, what the class was
    decided on (ICLabel: the probability of every class; electrode rules: the measures) and whether
    it was removed.

Which components are removed
  * Remove components: ticked in the editor window (double-click the block), which lists IC1..ICn with
    a preview of each component and its correlation with the reference channel (stored as "1, 3").
  * Automatic: with a reference channel (picked from the input's channels, e.g. an EOG / ECG channel or
    a channel next to the stimulation site), every component whose correlation with that channel is at
    least the threshold (absolute value) is removed too.
  * Classify components: every component whose class is one of the chosen classes is removed too.
      - Electrode array (ic_rules.py): rules on each component's spectrum, rhythm and spread over the
        channels, for probes / mesh / depth electrodes without head positions (e.g. rat STN). Classes:
        Neural, Line noise, Heart, Muscle, Channel noise, Other.
      - ICLabel (iclabel.py, packages mne-icalabel + onnxruntime): the EEGLAB network, scalp EEG only
        (channels named Fp1, Cz, ...). Removes a component only with at least the minimum probability.

A long signal still in its file (LazyArray, large recordings): only the fitting samples are read (the same ones),
and "out" and "sources" are ComputedArrays computed when read, CHUNK samples at a time exactly as the whole
computation does (the same result bit for bit). Classifying looks at every component over the whole recording,
so with Classify components on the whole signal is computed in memory (when it fits).

Settings, removal, outputs and the run are shared with "Extended Infomax ICA" (modlib/internal/preprocess/ica_common.py);
this block gives its fit (FastICA on at most MAX_FIT_SAMPLES clean samples).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from nims.api import LazyArray, SignalData, param, processor, warn
from nims.modlib.internal.preprocess import ica_common as common
from nims.modlib.internal.preprocess.ica_common import ELECTRODE, ICLABEL, OFF  # noqa: F401  (names of the choices)

BLOCK_NAME = "FastICA artifact removal"
MAX_FIT_SAMPLES = 200_000
SEED = 0
CHUNK = common.CHUNK


def component_correlations(x: SignalData, sources: SignalData, ref_channel: str) -> np.ndarray:
    """Correlation of each component with the reference channel, on the block's fitting samples."""
    return common.component_correlations(x, sources, ref_channel, MAX_FIT_SAMPLES)


@dataclass
class IcaParams(common.IcaCommonParams):
    max_iter: int = param(1000, label="Max iterations", min=10, max=100000)


def fit_ica(X: np.ndarray, k: int, max_iter: int):
    """Fit FastICA on X (n_samples, n_channels). Returns (unmixing W, mixing A, mean), sorted by size."""
    from sklearn.decomposition import FastICA
    from sklearn.exceptions import ConvergenceWarning
    ica = FastICA(n_components=k, whiten="unit-variance", random_state=SEED, max_iter=max_iter)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        ica.fit(X)
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        warn(f"ICA did not fully converge in {max_iter} iterations: raise Max iterations or use fewer components.")
    W, A = common.by_size(ica.components_, ica.mixing_)   # sources have unit variance: size = mixing column norm
    return W, A, ica.mean_


def memory(p: IcaParams, inputs) -> int:
    x = inputs.get("in")
    size = x.n_channels * x.n_samples * 4
    if not isinstance(x.data, LazyArray):
        return 10 * size   # the fit in float64 (data, centred, whitened), sources, out
    fit = x.n_channels * min(x.n_samples, MAX_FIT_SAMPLES) * 8 * 4
    if p.classify != OFF:   # every component over the whole recording, and the output, in memory
        k = int(p.n_components) or x.n_channels
        return fit + 2 * size + k * x.n_samples * 4
    return fit + 4 * x.n_channels * min(CHUNK, x.n_samples) * 8


@processor(BLOCK_NAME, inputs={"in": SignalData}, outputs={"out": SignalData, "sources": SignalData},
           params=IcaParams, window=BLOCK_NAME, outputs_fn=common.outputs_for, stream="two_pass", memory=memory)
def ica(p: IcaParams, **inputs) -> dict:
    """FastICA: remove chosen, reference-correlated or classified components; also outputs the components
    (and their classes)."""
    return common.run_ica(p, inputs["in"], lambda X, k: fit_ica(X, k, p.max_iter), BLOCK_NAME, MAX_FIT_SAMPLES,
                          in_file_ok=True, chunk=CHUNK, fit_key=("FastICA", int(p.max_iter)))
