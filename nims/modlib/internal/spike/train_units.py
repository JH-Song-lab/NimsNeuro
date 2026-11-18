"""Shared parts of the spike blocks (Firing Rate, ISI Histogram, Correlogram, Spike-triggered average); not a
block.

Units are named and chosen as in the PSTH block (its make_units / select_units / unit_options): with Spikes
every channel that has spikes is a unit ("5"); with Clusters each cluster is a unit ("5/1": channel /
cluster), or "per channel" pools the clusters of a channel. Each unit also carries its curation label
(good / mua / noise / unsorted, from Spike Curation) so the tables can be filtered or grouped by it.

What the block windows draw: the blocks output one table, and attach to it the numbers behind the
picture (attach_plot / plot_of), so the window never has to compute anything itself:
    UnitPlot     one histogram per unit (or unit pair) on shared bins: rate, ISI, correlograms
                 (the Spike-triggered average block has its own StaPlot: mean ± SEM per unit and channel).
The attachment lives only in memory, next to the table (a saved table is just the table).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from nims.framework.core.params import Pick
from nims.framework.datatype import ClusterData, SpikeData
from nims.framework.core.block_plot import attach_plot, plot_of  # noqa: F401  (the blocks import them from here)
from nims.modules.processor.events.psth import UNIT_MODES, make_units, select_units, unit_options  # noqa: F401

PAIR_SEP = " × "
MAX_PAIR_OPTIONS = 5000


@dataclass
class Unit:
    name: str
    channel: object
    cluster: int          # -1 = every spike of the channel
    label: str            # curation label ("" when the input has no per-cluster units)
    times: np.ndarray     # sorted spike times (s)


def units_pick() -> Pick:
    return Pick("many", lambda inputs, p: unit_options(inputs, p), empty="all", all_toggle=True)


def per_cluster(x, mode: str) -> bool:
    return isinstance(x, ClusterData) and mode == "per cluster" and len(x.labels) == x.n_spikes


def get_units(x, mode: str, chosen: str, block: str) -> list[Unit]:
    """The chosen units of spike input `x`, with sorted times; ValueError (naming `block`) when none."""
    if not isinstance(x, SpikeData):
        raise ValueError(f"{block}: connect spikes (Spike Detection) or clusters (Spike Clustering / Curation).")
    try:
        units = select_units(make_units(x, mode), chosen)
    except ValueError as e:
        raise ValueError(str(e).replace("PSTH:", f"{block}:", 1)) from None
    if not units:
        raise ValueError(f"{block}: the spike input has no spikes.")
    labelled = per_cluster(x, mode)
    times = x.peak_times
    return [Unit(name, ch, int(k), x.group_of(ch, k) if labelled and k >= 0 else "", np.sort(times[m]))
            for name, ch, k, m in units]


def unit_columns(units: list[Unit], labelled: bool, repeat=None) -> dict:
    """unit / channel (/ cluster / unit_label) columns, each unit repeated `repeat[i]` times (default 1)."""
    rep = [1] * len(units) if repeat is None else list(repeat)
    cols = {"unit": [], "channel": []}
    if labelled:
        cols["cluster"], cols["unit_label"] = [], []
    for u, n in zip(units, rep):
        cols["unit"] += [u.name] * n
        cols["channel"] += [u.channel] * n
        if labelled:
            cols["cluster"] += [u.cluster] * n
            cols["unit_label"] += [u.label] * n
    return cols


def pair_name(a: str, b: str) -> str:
    return f"{a}{PAIR_SEP}{b}"


def all_pairs(names: list[str]) -> list[tuple[str, str]]:
    return [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]


def pair_options(inputs: dict, p) -> list[tuple[str, str]]:
    """Pairs of the chosen units ("5/0 × 5/1"), for the editor's check list."""
    x = inputs.get("spikes")
    if not isinstance(x, SpikeData):
        return []
    try:
        units = select_units(make_units(x, p.unit_mode), p.units)
    except ValueError:
        units = make_units(x, p.unit_mode)
    names = [u[0] for u in units]
    return [(pair_name(a, b), pair_name(a, b)) for a, b in all_pairs(names)[:MAX_PAIR_OPTIONS]]


# --- what the block windows draw -----------------------------------------------------------------------


@dataclass
class UnitPlot:
    """One histogram per item (unit "5/1" or pair "5/0 × 5/1") on shared bins, as the block window draws it."""
    measure: str                      # "rate" / "isi" / "acg" / "ccg"
    title: str
    items: list
    edges: np.ndarray                 # shared bin edges, in x_units
    values: np.ndarray                # (n_items, n_bins) what the bars show (rate in Hz, counts, …)
    smooth: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))  # (n_items, n_bins) line over the bars
    texts: list = field(default_factory=list)   # one line per item: spikes, rate, violations, …
    labels: list = field(default_factory=list)  # curation label of each item ("" when none)
    band: tuple | None = None         # (lo, hi) shaded on the x axis (refractory period)
    zero_line: bool = False           # dashed line at x = 0 (correlograms)
    x_label: str = ""
    x_units: str = ""
    y_label: str = ""
    y_units: str = ""

    @property
    def n_items(self) -> int:
        return len(self.items)

    @property
    def has_smooth(self) -> bool:
        return self.smooth.shape == self.values.shape and self.smooth.size > 0

    def centres(self) -> np.ndarray:
        return (self.edges[:-1] + self.edges[1:]) / 2


def item_head(name: str, label: str = "", label_b: str = "") -> str:
    """'5/1 (good)' or '5/0 × 5/1 (good × mua)' for the info line of the window."""
    if label_b:
        return f"{name} ({label or '-'} × {label_b})"
    return f"{name} ({label})" if label else name
