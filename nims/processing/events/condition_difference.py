"""Block: Condition difference — average of the epochs of label A minus the average of label B.

Typical use: "deviant" − "standard" (mismatch negativity), "stim" − "sham". Tick the labels of each
condition in the editor window (double-click the block): the lists hold the labels present in the
epochs. Several labels may be pooled on one side ("tone1, tone2"). The output is a signal with time 0 at the event onset (like
Epoch average), so every signal block and the Signal view can show it; Measure can then measure it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nims.framework.core.params import Pick, param, split_list, to_dict
from nims.framework.core.registry import processor
from nims.framework.core.warnings import warn
from nims.framework.datatype import EpochedData, SignalData
from nims.processing._pickers import label_options

BLOCK_NAME = "Condition difference"
METHODS = ["mean", "median"]


@dataclass
class ConditionDifferenceParams:
    label_a: str = param("", label="Label A", help='Event label(s) of the first condition, e.g. "deviant"',
                         pick=Pick("many", label_options("in"), empty="(choose)"))
    label_b: str = param("", label="Label B", help='Event label(s) subtracted from A, e.g. "standard"',
                         pick=Pick("many", label_options("in"), empty="(choose)"))
    method: str = param("mean", label="Average", choices=METHODS)


def _labels_text(x: EpochedData) -> str:
    names = sorted(set(x.epoch_labels))
    return ", ".join(f'"{s}"' for s in names[:30]) + (" …" if len(names) > 30 else "") if names else "-"


def _rows(x: EpochedData, text: str, side: str) -> list[int]:
    wanted = split_list(text)
    if not wanted:
        raise ValueError(f"Condition difference: choose the event label(s) of condition {side} "
                         f"(double-click the block). "
                         f"Labels in the epochs: {_labels_text(x)}")
    missing = [s for s in wanted if s not in set(x.epoch_labels)]
    if missing:
        raise ValueError(f"Condition difference: no epochs with label {', '.join(repr(s) for s in missing)} "
                         f"(condition {side}). Labels in the epochs: {_labels_text(x)}")
    return [i for i, s in enumerate(x.epoch_labels) if s in set(wanted)]


@processor(BLOCK_NAME, inputs={"in": EpochedData}, outputs={"out": SignalData},
           params=ConditionDifferenceParams, category="Events", window="Settings form")
def condition_difference(p: ConditionDifferenceParams, **inputs) -> SignalData:
    """Average of the label-A epochs minus the average of the label-B epochs (time 0 = onset)."""
    x: EpochedData = inputs["in"]
    a, b = _rows(x, p.label_a, "A"), _rows(x, p.label_b, "B")
    if set(a) & set(b):
        warn("Condition difference: some epochs are in both A and B")
    func = np.median if p.method == "median" else np.mean
    diff = func(np.asarray(x.data[a], np.float64), axis=0) - func(np.asarray(x.data[b], np.float64), axis=0)
    step = {"op": BLOCK_NAME, "epochs_a": len(a), "epochs_b": len(b), **to_dict(p)}
    kw = dict(x.inherit(), history=list(x.history) + [step], bad_intervals=[])
    return SignalData(data=diff.astype(np.float32), t0=-x.t_pre, **kw)
