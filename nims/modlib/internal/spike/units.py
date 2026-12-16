"""Units of a spike input, named and chosen the same way in every block that works per unit (PSTH, the
spike-train blocks, Unit comparison, Waveform metrics).

With Spikes every channel that has spikes is a unit ("5"). With Clusters each cluster is a unit ("5/0", "5/1":
channel / cluster); "per channel" pools the clusters of a channel. Unclustered spikes (cluster -1) are left out
in per-cluster mode.
"""
from __future__ import annotations

import numpy as np

from nims.api import ClusterData, SpikeData

UNIT_MODES = ["per cluster", "per channel"]


def unit_options(inputs: dict, p) -> list[tuple[str, str]]:
    """Units of the spikes input ("5" or "5/1") with their spike counts, for the editor's check list."""
    x = inputs.get("spikes")
    if not isinstance(x, SpikeData):
        return []
    return [(name, f"{name}  ({int(mask.sum())} spikes)") for name, _, _, mask in make_units(x, p.unit_mode)]


def make_units(x: SpikeData, mode: str, skip_bad: bool = False) -> list[tuple[str, object, int, np.ndarray]]:
    """[(name, channel id, cluster (-1 = all), spike mask)] in channel order. skip_bad: leave out the spikes'
    bad channels (blocks with "Leave out artifacts")."""
    per_cluster = isinstance(x, ClusterData) and mode == "per cluster" and len(x.labels) == x.n_spikes
    present = x.counts()
    order = [c for c in x.channels if c in present] + [c for c in present if c not in x.channels]
    if skip_bad and getattr(x, "bad_channels", None):
        bad = set(x.bad_channels)
        order = [c for c in order if c not in bad]
    out = []
    for ch in order:
        m = x.mask(ch)
        if per_cluster:
            for k in x.cluster_ids(ch):
                out.append((f"{ch}/{k}", ch, int(k), m & (x.labels == k)))
        else:
            out.append((str(ch), ch, -1, m))
    return out


def select_units(units: list, text: str) -> list:
    """Keep the units named in `text` ("5, 7/1"); raises ValueError with the available names."""
    items = [s.strip() for s in str(text or "").replace(";", ",").split(",") if s.strip()]
    if not items:
        return units
    keep, unknown = [], []
    for item in items:
        if "/" in item:
            hit = [u for u in units if u[0] == item]
        else:
            hit = [u for u in units if str(u[1]) == item]
        if not hit:
            unknown.append(item)
        keep += [u for u in hit if u not in keep]
    if unknown:
        names = [u[0] for u in units]
        listed = ", ".join(names[:40]) + (" …" if len(names) > 40 else "")
        raise ValueError(f"PSTH: unknown unit(s) {', '.join(unknown)}. Units: {listed or '-'}")
    return keep
