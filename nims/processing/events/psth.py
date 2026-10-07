"""Block: PSTH — spikes around events: raster + peri-stimulus time histogram per unit.

Inputs: spikes (Spikes, or Clusters for one PSTH per sorted unit) and events (Events block).
For every event (a "trial") the spikes from `before` s before to `after` s after it are collected
and counted in bins of `bin size` ms.

  * Units: with Spikes every channel that has spikes is a unit ("5"). With Clusters each cluster is
    a unit ("5/0", "5/1": channel / cluster); "per channel" pools the clusters of a channel.
    Unclustered spikes (cluster -1) are left out in per-cluster mode.
  * `Units` keeps only some units: "5, 7" (every unit of channels 5 and 7) or "5/1" (one cluster);
    empty = every unit. In the editor window (double-click the block) they are ticked in a list of the
    units actually present.
  * `Event labels` keeps only some events ("stim, tone"; empty = all), ticked in a list of the labels
    of the events input; "Separate labels" makes one histogram per event label instead of one over
    all trials.
  * Events whose window overlaps a bad interval of the spikes are dropped ("Drop trials with artifacts").

Outputs
  * psth:  raster + histogram data, shown by the "PSTH + raster" scope (unit picker).
  * table: one row per unit × label × bin: unit, channel, cluster, label, bin_start / bin_end (s from
           the event), count (spikes summed over trials), trials, rate_hz (= count / trials / bin size).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nims.core.params import Pick, param, to_dict
from nims.core.registry import processor
from nims.core.warnings import warn
from nims.data import ClusterData, EventData, SpikeData, TableData
from nims.data.psth import PsthData
from nims.processing._pickers import labels_pick

from .epochs import parse_labels

BLOCK_NAME = "PSTH"
UNIT_MODES = ["per cluster", "per channel"]
MAX_BINS = 100_000


def unit_options(inputs: dict, p) -> list[tuple[str, str]]:
    """Units of the spikes input ("5" or "5/1") with their spike counts, for the editor's check list."""
    x = inputs.get("spikes")
    if not isinstance(x, SpikeData):
        return []
    return [(name, f"{name}  ({int(mask.sum())} spikes)") for name, _, _, mask in make_units(x, p.unit_mode)]


@dataclass
class PsthParams:
    before: float = param(0.5, label="Before (s)", min=0.0, decimals=4, help="Time before each event")
    after: float = param(1.0, label="After (s)", min=0.0, decimals=4, help="Time after each event")
    bin_ms: float = param(10.0, label="Bin size (ms)", min=0.001, decimals=3, help="Width of each histogram bin")
    labels: str = param("", label="Event labels", help="Only events with these labels (nothing chosen = all)",
                        pick=labels_pick("events"))
    split_labels: bool = param(False, label="Separate labels",
                               help="One histogram per event label (off: one over every trial)")
    units: str = param("", label="Units",
                       help="Only these units: channels (5) or channel / cluster (5/1); nothing chosen = all",
                       pick=Pick("many", lambda inputs, p: unit_options(inputs, p), empty="all", all_toggle=True))
    unit_mode: str = param("per cluster", label="Clusters", choices=UNIT_MODES,
                           help="Clusters input: one unit per cluster, or pool the clusters of each channel")
    reject_bad: bool = param(True, label="Drop trials with artifacts",
                             help="Drop events whose window overlaps a bad interval")


def make_units(x: SpikeData, mode: str) -> list[tuple[str, object, int, np.ndarray]]:
    """[(name, channel id, cluster (-1 = all), spike mask)] in channel order."""
    per_cluster = isinstance(x, ClusterData) and mode == "per cluster" and len(x.labels) == x.n_spikes
    present = x.counts()
    order = [c for c in x.channels if c in present] + [c for c in present if c not in x.channels]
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


def bin_edges(before: float, after: float, bin_ms: float) -> np.ndarray:
    size = float(bin_ms) / 1000.0
    span = float(before) + float(after)
    if size <= 0:
        raise ValueError("PSTH: the bin size must be > 0 ms.")
    if span <= 0:
        raise ValueError("PSTH: the window is empty (set Before / After).")
    n = int(np.ceil(span / size - 1e-9))
    if n > MAX_BINS:
        raise ValueError(f"PSTH: {n} bins is too many; use a larger bin size.")
    return np.round(-float(before) + np.arange(n + 1) * size, 9)


def peri_event(times: np.ndarray, onsets: np.ndarray, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    """(trial index, time from onset) of every spike in [onset + lo, onset + hi). `times` sorted.

    Times from the onset are rounded to 1 ns so a spike exactly on a bin edge (e.g. 50 ms after the
    event) always falls in the bin that starts there, whatever the floating point noise."""
    a = np.searchsorted(times, onsets + lo - 1e-6, "left")
    b = np.searchsorted(times, onsets + hi + 1e-6, "left")
    n = b - a
    trial = np.repeat(np.arange(len(onsets)), n)
    if not len(trial):
        return trial, np.zeros(0)
    idx = np.repeat(a - np.cumsum(np.concatenate([[0], n[:-1]])), n) + np.arange(n.sum())
    rel = np.round(times[idx] - onsets[trial], 9)
    keep = (rel >= round(lo, 9)) & (rel < round(hi, 9))
    return trial[keep], rel[keep]


@processor(BLOCK_NAME, inputs={"spikes": SpikeData, "events": EventData},
           outputs={"psth": PsthData, "table": TableData}, params=PsthParams, category="Events",
           window="Settings form")
def psth(p: PsthParams, **inputs) -> dict:
    """Raster and peri-stimulus time histogram of each unit around the events."""
    x: SpikeData = inputs["spikes"]
    ev: EventData = inputs["events"]
    edges = bin_edges(p.before, p.after, p.bin_ms)
    idx = ev.select(parse_labels(p.labels))
    if p.labels.strip() and not len(idx):
        raise ValueError(f'PSTH: no events with labels "{p.labels}". '
                         f"Labels in the input: {', '.join(sorted(set(ev.labels))) or '-'}")
    onsets = ev.times[idx]
    labels = [ev.labels[i] for i in idx]
    if p.reject_bad and x.bad_intervals and len(onsets):
        bad = np.zeros(len(onsets), bool)
        for a, b in x.bad_intervals:
            bad |= (onsets + edges[0] < b) & (onsets + edges[-1] > a)
        if bad.any():
            warn(f"PSTH: {int(bad.sum())} trial(s) overlap a bad interval and were dropped")
            onsets, labels = onsets[~bad], [s for s, k in zip(labels, bad) if not k]
    if not len(onsets):
        raise ValueError("PSTH: no events (connect an Events block with at least one event).")

    units = select_units(make_units(x, p.unit_mode), p.units)
    if not units:
        raise ValueError("PSTH: the spike input has no spikes.")
    times = x.peak_times
    s_unit, s_trial, s_time = [], [], []
    for u, (_, _, _, mask) in enumerate(units):
        t = np.sort(times[mask])
        trial, rel = peri_event(t, onsets, edges[0], edges[-1])
        s_unit.append(np.full(len(trial), u, np.int32))
        s_trial.append(trial.astype(np.int32))
        s_time.append(rel)
    step = {"op": BLOCK_NAME, "trials": int(len(onsets)), "units": len(units), **to_dict(p)}
    out = PsthData(units=[u[0] for u in units], unit_channel=[u[1] for u in units],
                   unit_cluster=[u[2] for u in units], bin_edges=edges, trial_times=onsets, trial_labels=labels,
                   spike_unit=np.concatenate(s_unit), spike_trial=np.concatenate(s_trial),
                   spike_time=np.concatenate(s_time), source=dict(x.source),
                   history=list(x.history) + [step])

    groups = [[s] for s in out.labels()] if p.split_labels else [None]
    size = out.bin_size
    cols = {k: [] for k in ("unit", "channel", "cluster", "label", "bin_start", "bin_end", "count", "trials",
                            "rate_hz")}
    for u, (name, ch, k, _) in enumerate(units):
        for g in groups:
            counts, n = out.histogram(u, g)
            nb = len(counts)
            cols["unit"] += [name] * nb
            cols["channel"] += [ch] * nb
            cols["cluster"] += [k] * nb
            cols["label"] += [g[0] if g else "all"] * nb
            cols["bin_start"] += list(np.round(edges[:-1], 9))
            cols["bin_end"] += list(np.round(edges[1:], 9))
            cols["count"] += [int(c) for c in counts]
            cols["trials"] += [n] * nb
            cols["rate_hz"] += list(counts / (n * size) if n else counts * 0.0)
    if not isinstance(x, ClusterData) or p.unit_mode != "per cluster":
        del cols["cluster"]
    table = TableData.from_columns(cols, source=dict(x.source, name=BLOCK_NAME), history=out.history)
    return {"psth": out, "table": table}
