"""Block: common average (CAR) / common median (CMR) reference. Legacy carFilter / cmrFilter."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nims.core.params import param, parse_id_list, to_dict
from nims.core.registry import processor
from nims.data import SignalData


@dataclass
class RereferenceParams:
    method: str = param("CAR (mean)", label="Method", choices=["CAR (mean)", "CMR (median)"])
    exclude: str = param("", label="Exclude channels", help="Channel ids left out of the reference")


@processor("Re-reference", inputs={"in": SignalData}, outputs={"out": SignalData},
           params=RereferenceParams, category="Filter")
def rereference(p: RereferenceParams, **inputs) -> SignalData:
    """Subtract the mean (CAR) or median (CMR) of the non-excluded channels from every channel."""
    x: SignalData = inputs["in"]
    ex = set(parse_id_list(p.exclude) or [])
    rows = [i for i, c in enumerate(x.channels) if c not in ex]
    if not rows:
        raise ValueError("All channels excluded.")
    ref = (np.median if p.method.startswith("CMR") else np.mean)(x.data[rows, :], axis=0, keepdims=True)
    return x.derive((x.data - ref).astype(np.float32, copy=False), {"op": "Re-reference", **to_dict(p)})
