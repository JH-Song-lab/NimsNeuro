"""Block: Epoch average — mean (or median) over epochs, as a signal (e.g. an evoked response / ERP).

The output is a continuous signal whose time axis is relative to the onset (t0 = -before), so every
signal block and the Signal view can show it. `labels` averages only some epochs ("stim"; empty = all),
ticked in the editor window (double-click the block) from the labels present in the epochs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nims.framework.core.params import param, split_list, to_dict
from nims.framework.core.registry import processor
from nims.framework.datatype import EpochedData, SignalData
from nims.processing._pickers import labels_pick

BLOCK_NAME = "Epoch average"
METHODS = ["mean", "median"]


@dataclass
class EpochAverageParams:
    method: str = param("mean", label="Method", choices=METHODS)
    labels: str = param("", label="Event labels", help="Only epochs with these labels (nothing chosen = all)",
                        pick=labels_pick("in"))


@processor(BLOCK_NAME, inputs={"in": EpochedData}, outputs={"out": SignalData},
           params=EpochAverageParams, category="Events", window="Settings form")
def epoch_average(p: EpochAverageParams, **inputs) -> SignalData:
    """Average the epochs into one signal (time 0 = event onset)."""
    x: EpochedData = inputs["in"]
    wanted = set(split_list(p.labels))
    rows = [i for i in range(x.n_epochs)
            if not wanted or (i < len(x.epoch_labels) and x.epoch_labels[i] in wanted)]
    if not rows:
        raise ValueError(f'Epoch average: no epochs with labels "{p.labels}". '
                         f"Labels: {', '.join(sorted(set(x.epoch_labels))) or '-'}")
    func = np.median if p.method == "median" else np.mean
    data = func(np.asarray(x.data[rows], dtype=np.float64), axis=0).astype(np.float32)
    step = {"op": BLOCK_NAME, "epochs": len(rows), **to_dict(p)}
    kw = dict(x.inherit(), history=list(x.history) + [step], bad_intervals=[])
    return SignalData(data=data, t0=-x.t_pre, **kw)
