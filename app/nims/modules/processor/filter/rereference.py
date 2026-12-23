"""Block: common average (CAR) / common median (CMR) reference. Legacy carFilter / cmrFilter.

Channels marked bad (x.bad_channels, see nims/framework/datatype/annotations.py) are left out of the
reference automatically, in addition to the `exclude` list. Every channel (bad ones too)
still has the reference subtracted. The channels to exclude are ticked in the editor window
(double-click the block) from the input's channels.

A long signal still in its file (LazyArray, large recordings): the reference is a per-sample mean / median over
channels, so the block returns a ComputedArray and each part read later is computed from that part alone, with
exactly the values of the whole computation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nims.api import ComputedArray, LazyArray, Pick, SignalData, channel_options, param, parse_id_list, processor, \
    to_dict


@dataclass
class RereferenceParams:
    method: str = param("CAR (mean)", label="Method", choices=["CAR (mean)", "CMR (median)"])
    exclude: str = param("", label="Exclude channels",
                         help="Channels left out of the reference (bad channels are always left out)",
                         pick=Pick("many", channel_options("in"), empty="none"))


def reference_part(x, rows, a: int, b: int, ref_rows, median: bool) -> np.ndarray:
    """Samples a..b of the re-referenced signal (rows: None = all) — ComputedArray's compute function."""
    blk = x.read(None, a, b)
    ref = (np.median if median else np.mean)(blk[ref_rows, :], axis=0, keepdims=True)
    out = (blk - ref).astype(np.float32, copy=False)
    return out if rows is None else out[np.asarray(rows, np.int64)]


def memory(p: RereferenceParams, inputs) -> int:
    x = inputs.get("in")
    if isinstance(x.data, LazyArray):
        return 0
    return 3 * x.n_channels * x.n_samples * 4


@processor("Re-reference", inputs={"in": SignalData}, outputs={"out": SignalData},
           params=RereferenceParams, window="Settings form", stream="chunk", memory=memory)
def rereference(p: RereferenceParams, **inputs) -> SignalData:
    """Subtract the mean (CAR) or median (CMR) of the non-excluded, non-bad channels from every channel."""
    x: SignalData = inputs["in"]
    ex = set(parse_id_list(p.exclude) or [])
    bad = [c for c in x.bad_channels if c in set(x.channels) and c not in ex]
    ex |= set(bad)
    rows = [i for i, c in enumerate(x.channels) if c not in ex]
    if not rows:
        raise ValueError("All channels excluded from the reference (exclude list and bad channels).")
    step = {"op": "Re-reference", **to_dict(p)}
    if bad:
        step["excluded_bad_channels"] = bad
    if isinstance(x.data, LazyArray):   # long signal: each part computed when read
        params = {"ref_rows": np.asarray(rows, np.int64), "median": p.method.startswith("CMR")}
        return x.derive(ComputedArray(x.data, reference_part, x.data.shape, params, name="Re-reference"), step)
    ref = (np.median if p.method.startswith("CMR") else np.mean)(x.data[rows, :], axis=0, keepdims=True)
    return x.derive((x.data - ref).astype(np.float32, copy=False), step)
