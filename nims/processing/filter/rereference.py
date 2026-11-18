"""Block: common average (CAR) / common median (CMR) reference. Legacy carFilter / cmrFilter.

Channels marked bad (x.bad_channels, see nims/framework/datatype/annotations.py) are left out of the
reference automatically, in addition to the `exclude` list. Every channel (bad ones too)
still has the reference subtracted. The channels to exclude are ticked in the editor window
(double-click the block) from the input's channels.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nims.framework.core.params import Pick, param, parse_id_list, to_dict
from nims.framework.core.registry import processor
from nims.framework.datatype import SignalData
from nims.processing._pickers import channel_options


@dataclass
class RereferenceParams:
    method: str = param("CAR (mean)", label="Method", choices=["CAR (mean)", "CMR (median)"])
    exclude: str = param("", label="Exclude channels",
                         help="Channels left out of the reference (bad channels are always left out)",
                         pick=Pick("many", channel_options("in"), empty="none"))


@processor("Re-reference", inputs={"in": SignalData}, outputs={"out": SignalData},
           params=RereferenceParams, category="Filter", window="Settings form")
def rereference(p: RereferenceParams, **inputs) -> SignalData:
    """Subtract the mean (CAR) or median (CMR) of the non-excluded, non-bad channels from every channel."""
    x: SignalData = inputs["in"]
    ex = set(parse_id_list(p.exclude) or [])
    bad = [c for c in x.bad_channels if c in set(x.channels) and c not in ex]
    ex |= set(bad)
    rows = [i for i, c in enumerate(x.channels) if c not in ex]
    if not rows:
        raise ValueError("All channels excluded from the reference (exclude list and bad channels).")
    ref = (np.median if p.method.startswith("CMR") else np.mean)(x.data[rows, :], axis=0, keepdims=True)
    step = {"op": "Re-reference", **to_dict(p)}
    if bad:
        step["excluded_bad_channels"] = bad
    return x.derive((x.data - ref).astype(np.float32, copy=False), step)
