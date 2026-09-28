"""Block: cut a continuous signal into fixed-length (optionally overlapping) epochs."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nims.core.params import param, to_dict
from nims.core.registry import processor
from nims.data import EpochedData, SignalData


@dataclass
class EpochParams:
    length: float = param(1.0, label="Epoch length (s)", min=0.001, decimals=4)
    step: float = param(0.0, label="Step (s)", min=0.0, decimals=4, help="0 = same as length")


@processor("Epoch (fixed)", inputs={"in": SignalData}, outputs={"out": EpochedData},
           params=EpochParams, category="Basic")
def epoch_fixed(p: EpochParams, **inputs) -> EpochedData:
    """Cut a continuous signal into fixed-length (optionally overlapping) epochs."""
    x: SignalData = inputs["in"]
    n = int(round(p.length * x.fs))
    step = int(round((p.step or p.length) * x.fs))
    if n <= 0 or step <= 0 or n > x.n_samples:
        raise ValueError("Epoch length must be > 0 and shorter than the recording.")
    starts = np.arange(0, x.n_samples - n + 1, step)
    data = np.stack([x.data[:, s:s + n] for s in starts])
    return EpochedData(data=data, epoch_onsets=x.t0 + starts / x.fs,
                       **dict(x.inherit(), history=list(x.history) + [{"op": "Epoch (fixed)", **to_dict(p)}]))
