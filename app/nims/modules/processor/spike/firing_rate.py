"""Block: Firing Rate — spikes per second of each unit over the recording (rate histogram).

Input: spikes (Spikes, or Clusters for one rate per sorted unit; units are named and chosen as in PSTH:
"5" = channel, "5/1" = channel / cluster, "per channel" pools the clusters of a channel).
The recording (or only part of it) is cut into bins of `Bin size` seconds and the spikes of every unit are
counted per bin; rate = count / bin length (Hz). `Smoothing` draws a smoothed rate over the bars: a
Gaussian (width = its σ) or a moving average (width = the window), both in seconds.
With "Leave out artifacts" spikes inside bad intervals are not counted and a bin counts only its good time
(a bin that is all bad has no rate).

Double-click the block: its settings next to the rate histogram of one unit (picked in a list) or of all
units side by side, with the smoothed rate as a line; every change of a setting redraws at once.

Output: table — `Table rows` chooses what one row is:
  * per unit (summary): unit, channel (, cluster, unit_label), spikes, duration_s (good time),
    mean_rate_hz, peak_rate_hz, sd_rate_hz, cv_rate (sd / mean of the binned rate), active_bins (bins with
    at least one spike).
  * per bin: unit, channel (, cluster, unit_label), bin_start / bin_end (s), count, rate_hz
    (, rate_smooth_hz with smoothing).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nims.api import SpikeData, TableData, attach_plot, param, processor, to_dict
from nims.modlib.internal.spike.spike_train import rate_histogram, recording_span, smooth_rate
from nims.modlib.internal.spike.train_units import (UNIT_MODES, UnitPlot, get_units, item_head, per_cluster,
                                                    unit_columns, units_pick)

BLOCK_NAME = "Firing Rate"
SMOOTHING = ["none", "Gaussian", "moving average"]
SUMMARY, PER_BIN = "per unit (summary)", "per bin"
ROWS = [SUMMARY, PER_BIN]


@dataclass
class FiringRateParams:
    bin_s: float = param(1.0, label="Bin size (s)", min=0.0001, decimals=4,
                         help="Width of each bin; rate = spikes in the bin / bin width")
    smoothing: str = param("none", label="Smoothing", choices=SMOOTHING,
                           help="Smoothed rate drawn over the bars (the per-bin table gets a rate_smooth_hz column)")
    smooth_s: float = param(5.0, label="Smoothing width (s)", min=0.0, decimals=4,
                            help="Gaussian: its σ; moving average: the window length",
                            show=lambda p: p.smoothing != "none")
    part: bool = param(False, label="Only part of the recording", help="Off: the whole recording",
                       recording=True)
    start: float = param(0.0, label="From (s)", decimals=4, show=lambda p: p.part, recording=True)
    end: float = param(60.0, label="To (s)", decimals=4, show=lambda p: p.part, recording=True)
    units: str = param("", label="Units",
                       help="Only these units: channels (5) or channel / cluster (5/1); nothing chosen = all",
                       pick=units_pick())
    unit_mode: str = param("per cluster", label="Clusters", choices=UNIT_MODES,
                           help="Clusters input: one unit per cluster, or pool the clusters of each channel")
    reject_bad: bool = param(True, label="Leave out artifacts",
                             help="Do not count spikes or time inside bad intervals")
    rows: str = param(SUMMARY, label="Table rows", choices=ROWS,
                      help="One row per unit (spikes, mean / peak rate, …) or one row per unit and bin")


@processor(BLOCK_NAME, inputs={"spikes": SpikeData}, outputs={"table": TableData}, params=FiringRateParams,
           window=BLOCK_NAME)
def firing_rate(p: FiringRateParams, **inputs) -> TableData:
    """Firing rate (spikes/s) of each unit in bins over the recording, optionally smoothed."""
    x = inputs.get("spikes")
    units = get_units(x, p.unit_mode, p.units, BLOCK_NAME, skip_bad=p.reject_bad)
    if p.part:
        start, end = float(p.start), float(p.end)
        if end <= start:
            raise ValueError(f"{BLOCK_NAME}: 'To' ({end:g} s) must be after 'From' ({start:g} s).")
    else:
        start, end = recording_span(x)
        if end <= start:
            raise ValueError(f"{BLOCK_NAME}: the recording length is unknown (no spikes).")
    bad = [list(iv) for iv in x.bad_intervals] if p.reject_bad else []
    try:
        hists = [rate_histogram(u.times, start, end, float(p.bin_s), bad) for u in units]
    except ValueError as e:
        raise ValueError(f"{BLOCK_NAME}: {e}.") from None
    edges, _, good = hists[0]
    counts = np.stack([h[1] for h in hists]).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        rates = np.where(good > 1e-12, counts / np.where(good > 1e-12, good, 1.0), np.nan)
    smoothing = p.smoothing if p.smoothing in SMOOTHING else "none"
    smooth = np.stack([smooth_rate(r, float(p.bin_s), smoothing, float(p.smooth_s)) for r in rates]) \
        if smoothing != "none" else np.zeros((0, rates.shape[1]))

    labelled = per_cluster(x, p.unit_mode)
    total_good = float(good.sum())
    summary = unit_columns(units, labelled)
    for k in ("spikes", "duration_s", "mean_rate_hz", "peak_rate_hz", "sd_rate_hz", "cv_rate", "active_bins"):
        summary[k] = []
    texts = []
    ok = np.isfinite(rates[0])
    for i, u in enumerate(units):
        n = int(counts[i].sum())
        r = rates[i][ok]
        mean = n / total_good if total_good > 0 else float("nan")
        sd = float(np.std(r)) if len(r) else float("nan")
        summary["spikes"].append(n)
        summary["duration_s"].append(round(total_good, 6))
        summary["mean_rate_hz"].append(mean)
        summary["peak_rate_hz"].append(float(np.max(r)) if len(r) else float("nan"))
        summary["sd_rate_hz"].append(sd)
        summary["cv_rate"].append(sd / float(np.mean(r)) if len(r) and np.mean(r) > 0 else float("nan"))
        summary["active_bins"].append(int((counts[i] > 0).sum()))
        texts.append(f"{item_head(u.name, u.label)}: {n} spikes · mean {mean:.3g} Hz · "
                     f"peak {summary['peak_rate_hz'][-1]:.3g} Hz")

    step = {"op": BLOCK_NAME, "units": len(units), "start": start, "end": end, **to_dict(p)}
    history = list(x.history) + [step]
    if p.rows == PER_BIN:
        nb = len(edges) - 1
        cols = unit_columns(units, labelled, [nb] * len(units))
        cols["bin_start"] = list(np.round(np.tile(edges[:-1], len(units)), 9))
        cols["bin_end"] = list(np.round(np.tile(edges[1:], len(units)), 9))
        cols["count"] = counts.astype(int).ravel().tolist()
        cols["rate_hz"] = rates.ravel().tolist()
        if smooth.size:
            cols["rate_smooth_hz"] = smooth.ravel().tolist()
    else:
        cols = summary
    table = TableData.from_columns(cols, ids=[c for c in ("unit", "bin_start") if c in cols],
                                   info=["channel", "bin_end"],
                                   source=dict(x.source, name=BLOCK_NAME), history=history)
    plot = UnitPlot(measure="rate", title="Firing rate", items=[u.name for u in units], edges=edges, values=rates,
                    smooth=smooth, texts=texts, labels=[u.label for u in units], x_label="Time", x_units="s",
                    y_label="Rate", y_units="Hz")
    return attach_plot(table, plot)
