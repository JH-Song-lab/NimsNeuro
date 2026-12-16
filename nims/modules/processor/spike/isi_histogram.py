"""Block: ISI Histogram — how long each unit waits between two spikes (inter-spike intervals).

Input: spikes (Spikes, or Clusters for one histogram per sorted unit; units are named and chosen as in PSTH:
"5" = channel, "5/1" = channel / cluster, "per channel" pools the clusters of a channel).
The intervals between consecutive spikes of a unit are counted in bins of `Bin size` ms up to `Longest
interval` ms. A neuron cannot fire again within its refractory period (~1–2 ms): intervals shorter than
`Refractory period` are "violations" — many of them mean the unit mixes several neurons (or noise).
With "Leave out artifacts" an interval that spans a bad interval is not used.

Double-click the block: its settings next to the ISI histogram of one unit (picked in a list) or of all
units side by side, the refractory period shaded; every change of a setting redraws at once.

Output: table — `Table rows` chooses what one row is:
  * per unit (summary): unit, channel (, cluster, unit_label), spikes, intervals, violations, violation_pct,
    mean_isi_ms, median_isi_ms, mode_isi_ms (centre of the fullest bin), cv_isi (sd / mean), burst_pct
    (intervals < 10 ms). Every interval counts here, also those longer than the histogram.
  * per bin: unit, channel (, cluster, unit_label), bin_start_ms / bin_end_ms, count, fraction (of all the
    unit's intervals).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nims.api import SpikeData, TableData, attach_plot, param, processor, to_dict
from nims.modlib.internal.spike.spike_train import isi_counts
from nims.modlib.internal.spike.train_units import (UNIT_MODES, UnitPlot, get_units, item_head, per_cluster,
                                                    unit_columns, units_pick)

BLOCK_NAME = "ISI Histogram"
BURST_MS = 10.0
SUMMARY, PER_BIN = "per unit (summary)", "per bin"
ROWS = [SUMMARY, PER_BIN]


@dataclass
class IsiHistogramParams:
    bin_ms: float = param(1.0, label="Bin size (ms)", min=0.001, decimals=3, help="Width of each histogram bin")
    max_ms: float = param(100.0, label="Longest interval (ms)", min=0.01, decimals=3,
                          help="Intervals up to this length are drawn (all of them count in the summary)")
    refractory_ms: float = param(1.5, label="Refractory period (ms)", min=0.0, decimals=3,
                                 help="Intervals shorter than this are counted as violations")
    units: str = param("", label="Units",
                       help="Only these units: channels (5) or channel / cluster (5/1); nothing chosen = all",
                       pick=units_pick())
    unit_mode: str = param("per cluster", label="Clusters", choices=UNIT_MODES,
                           help="Clusters input: one unit per cluster, or pool the clusters of each channel")
    reject_bad: bool = param(True, label="Leave out artifacts",
                             help="Do not use intervals that span a bad interval")
    rows: str = param(SUMMARY, label="Table rows", choices=ROWS,
                      help="One row per unit (violations, median ISI, …) or one row per unit and bin")


def _stat(fn, a):
    return float(fn(a)) if len(a) else float("nan")


@processor(BLOCK_NAME, inputs={"spikes": SpikeData}, outputs={"table": TableData}, params=IsiHistogramParams,
           window=BLOCK_NAME)
def isi_histogram(p: IsiHistogramParams, **inputs) -> TableData:
    """Histogram of the intervals between spikes of each unit, with refractory-period violations."""
    x = inputs.get("spikes")
    units = get_units(x, p.unit_mode, p.units, BLOCK_NAME, skip_bad=p.reject_bad)
    bad = [list(iv) for iv in x.bad_intervals] if p.reject_bad else []
    try:
        hists = [isi_counts(u.times, float(p.bin_ms), float(p.max_ms), bad) for u in units]
    except ValueError as e:
        raise ValueError(f"{BLOCK_NAME}: {e}.") from None
    edges = hists[0][0]
    counts = np.stack([h[1] for h in hists]).astype(float)
    ref = float(p.refractory_ms)

    labelled = per_cluster(x, p.unit_mode)
    summary = unit_columns(units, labelled)
    keys = ("spikes", "intervals", "violations", "violation_pct", "mean_isi_ms", "median_isi_ms", "mode_isi_ms",
            "cv_isi", "burst_pct")
    for k in keys:
        summary[k] = []
    texts, fractions = [], []
    centres = (edges[:-1] + edges[1:]) / 2
    for u, (_, c, isi) in zip(units, hists):
        n = len(isi)
        viol = int((isi < ref).sum()) if ref > 0 else 0
        pct = 100.0 * viol / n if n else float("nan")
        mean = _stat(np.mean, isi)
        sd = _stat(np.std, isi)
        summary["spikes"].append(int(len(u.times)))
        summary["intervals"].append(n)
        summary["violations"].append(viol)
        summary["violation_pct"].append(pct)
        summary["mean_isi_ms"].append(mean)
        summary["median_isi_ms"].append(_stat(np.median, isi))
        summary["mode_isi_ms"].append(float(centres[int(np.argmax(c))]) if c.sum() else float("nan"))
        summary["cv_isi"].append(sd / mean if n and mean > 0 else float("nan"))
        summary["burst_pct"].append(100.0 * float((isi < BURST_MS).sum()) / n if n else float("nan"))
        fractions.append(c / n if n else c * 0.0)
        pct_text = f"{pct:.2f} %" if n else "-"
        texts.append(f"{item_head(u.name, u.label)}: {len(u.times)} spikes · {n} intervals · {viol} under "
                     f"{ref:g} ms ({pct_text}) · median {summary['median_isi_ms'][-1]:.3g} ms")

    step = {"op": BLOCK_NAME, "units": len(units), **to_dict(p)}
    history = list(x.history) + [step]
    if p.rows == PER_BIN:
        nb = len(edges) - 1
        cols = unit_columns(units, labelled, [nb] * len(units))
        cols["bin_start_ms"] = list(np.round(np.tile(edges[:-1], len(units)), 9))
        cols["bin_end_ms"] = list(np.round(np.tile(edges[1:], len(units)), 9))
        cols["count"] = counts.astype(int).ravel().tolist()
        cols["fraction"] = np.concatenate(fractions).tolist()
    else:
        cols = summary
    table = TableData.from_columns(cols, ids=[c for c in ("unit", "bin_start_ms") if c in cols],
                                   info=["channel", "bin_end_ms"],
                                   source=dict(x.source, name=BLOCK_NAME), history=history)
    plot = UnitPlot(measure="isi", title="ISI histogram", items=[u.name for u in units], edges=edges,
                    values=counts, texts=texts, labels=[u.label for u in units],
                    band=(0.0, ref) if ref > 0 else None, x_label="Interval", x_units="ms", y_label="Intervals")
    return attach_plot(table, plot)
