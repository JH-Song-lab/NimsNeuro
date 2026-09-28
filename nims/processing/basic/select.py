"""Block: keep a subset of channels and a time window."""
from __future__ import annotations

from dataclasses import dataclass

from nims.core.channels import select_rows
from nims.core.params import param, to_dict
from nims.core.registry import processor
from nims.data import SignalData


@dataclass
class SelectParams:
    channels: str = param("all", label="Channels", help='Channel ids, e.g. "all" or "1-8, 12"')
    t_start: float = param(0.0, label="Start (s)", min=0.0, decimals=4)
    t_end: float = param(0.0, label="End (s)", min=0.0, decimals=4, help="0 = until the end")


@processor("Select", inputs={"in": SignalData}, outputs={"out": SignalData},
           params=SelectParams, category="Basic")
def select(p: SelectParams, **inputs) -> SignalData:
    """Keep a subset of channels and a time window."""
    x: SignalData = inputs["in"]
    rows = select_rows(x.channels, p.channels)
    a = max(0, int(round(p.t_start * x.fs)))
    b = x.n_samples if p.t_end <= 0 else min(x.n_samples, int(round(p.t_end * x.fs)))
    if b <= a:
        raise ValueError("Empty time window.")
    names = [x.channel_names[r] for r in rows] if x.channel_names else []
    return x.derive(x.data[rows, a:b], {"op": "Select", **to_dict(p)},
                    channels=[x.channels[r] for r in rows], channel_names=names, t0=x.t0 + a / x.fs)
