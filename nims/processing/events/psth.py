"""Block: PSTH — spikes around events: a table of spike counts / rates per unit, with the raster and
the peri-stimulus time histogram in the block's window (double-click the block).

Inputs: spikes (Spikes, or Clusters for one PSTH per sorted unit) and events (Events block).
For every event (a "trial") the spikes from `before` s before to `after` s after it are collected
and counted in bins of `bin size` ms.

  * Units: with Spikes every channel that has spikes is a unit ("5"). With Clusters each cluster is
    a unit ("5/0", "5/1": channel / cluster); "per channel" pools the clusters of a channel.
    Unclustered spikes (cluster -1) are left out in per-cluster mode.
  * `Units` keeps only some units (ticked in a list of the units actually present; nothing ticked =
    every unit). `Event labels` keeps only some events (ticked from the labels of the events input).
    "Separate labels" gives each event label its own rows in the table instead of one over all trials.
  * Events whose window overlaps a bad interval of the spikes are dropped ("Drop trials with artifacts").

Output: one table ("table"); `Table rows` chooses its rows:
  * per bin (default): one row per unit × label × bin: unit, channel, cluster, label, bin_start /
    bin_end (s from the event), count (spikes summed over trials), trials, rate_hz (= count / trials /
    bin size).
  * per unit: one row per unit × label: unit, channel, cluster, label, trials, spikes (in the whole
    window), baseline_hz (mean rate before the event: spikes before 0 / trials / before; empty when
    before = 0), response_hz (mean rate after it: spikes from 0 on / trials / after), peak_hz (highest bin
    rate after the event) and peak_latency_ms (middle of that bin; empty without spikes after the event).
The cluster column is there only for Clusters input counted per cluster.

Window (double-click): the block settings on the left; on the right the raster of one unit (one row per
trial, a colour per event label) above its histogram (Hz), redrawn whenever a setting changes. The unit
and label boxes above the plots only change what is drawn. The block attaches the spike times around each
event to its table for the window (in memory only; nims/processing/_block_plot.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from nims.framework.core.params import Pick, param, split_list, to_dict
from nims.framework.core.registry import processor
from nims.framework.core.warnings import warn
from nims.framework.datatype import ClusterData, EventData, SpikeData, TableData
from nims.processing._block_plot import attach_plot
from nims.processing._pickers import labels_pick

BLOCK_NAME = "PSTH"
UNIT_MODES = ["per cluster", "per channel"]
PER_BIN, PER_UNIT = "per bin", "per unit"
ROW_MODES = [PER_BIN, PER_UNIT]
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
                               help="Rows per event label in the table (off: one over every trial)")
    units: str = param("", label="Units",
                       help="Only these units: channels (5) or channel / cluster (5/1); nothing chosen = all",
                       pick=Pick("many", lambda inputs, p: unit_options(inputs, p), empty="all", all_toggle=True))
    unit_mode: str = param("per cluster", label="Clusters", choices=UNIT_MODES,
                           help="Clusters input: one unit per cluster, or pool the clusters of each channel")
    reject_bad: bool = param(True, label="Drop trials with artifacts",
                             help="Drop events whose window overlaps a bad interval")
    rows: str = param(PER_BIN, label="Table rows", choices=ROW_MODES,
                      help="per bin: count and rate of every bin; per unit: baseline, response and peak rate "
                           "of each unit")


@dataclass
class PsthView:
    """What the PSTH window draws (attached to the output table, see nims/processing/_block_plot.py).

        units                       ["5", "7/0", …] unit names
        spike_unit/trial/time       flat arrays: unit index, trial index, time from the event (s)
        trial_labels                event label of each trial (trial = one event)
    """
    units: list
    bin_edges: np.ndarray
    trial_labels: list
    spike_unit: np.ndarray
    spike_trial: np.ndarray
    spike_time: np.ndarray
    unit_channel: list = field(default_factory=list)
    unit_cluster: list = field(default_factory=list)

    @property
    def n_units(self) -> int:
        return len(self.units)

    @property
    def n_trials(self) -> int:
        return len(self.trial_labels)

    @property
    def bin_size(self) -> float:
        return float(self.bin_edges[1] - self.bin_edges[0]) if len(self.bin_edges) > 1 else 0.0

    def labels(self) -> list[str]:
        return list(dict.fromkeys(self.trial_labels))

    def trials_of(self, labels=None) -> np.ndarray:
        """Trial indices whose label is in `labels` (None / empty = every trial)."""
        if not labels:
            return np.arange(self.n_trials)
        wanted = {str(s) for s in labels}
        return np.array([i for i, s in enumerate(self.trial_labels) if s in wanted], dtype=int)

    def spikes_of(self, unit: int, labels=None) -> tuple[np.ndarray, np.ndarray]:
        """(trial index, time from the event) of the spikes of unit `unit` in the chosen trials."""
        m = self.spike_unit == unit
        if labels:
            m &= np.isin(self.spike_trial, self.trials_of(labels))
        return self.spike_trial[m], self.spike_time[m]

    def histogram(self, unit: int, labels=None) -> tuple[np.ndarray, int]:
        """(spike count per bin summed over the chosen trials, number of trials)."""
        _, t = self.spikes_of(unit, labels)
        counts = np.histogram(t, self.bin_edges)[0] if len(self.bin_edges) > 1 else np.zeros(0, int)
        return counts, len(self.trials_of(labels))

    def rate(self, unit: int, labels=None) -> np.ndarray:
        """Mean firing rate per bin (Hz)."""
        counts, n = self.histogram(unit, labels)
        return counts / (n * self.bin_size) if n and self.bin_size else counts * 0.0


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


def unit_summary(view: PsthView, unit: int, labels, before: float, after: float) -> dict:
    """Values of one per-unit row: trials, spikes, baseline_hz, response_hz, peak_hz, peak_latency_ms."""
    _, t = view.spikes_of(unit, labels)
    counts, n = view.histogram(unit, labels)
    edges = view.bin_edges
    centers = (edges[:-1] + edges[1:]) / 2
    rate = counts / (n * view.bin_size) if n and view.bin_size else counts * 0.0
    post = centers >= 0
    peak_hz, latency = 0.0, float("nan")
    if post.any() and n and (t >= 0).any():
        k = int(np.argmax(np.where(post, rate, -np.inf)))
        peak_hz, latency = float(rate[k]), round(1000.0 * float(centers[k]), 6)
    return {"trials": n, "spikes": int(len(t)),
            "baseline_hz": float((t < 0).sum() / (n * before)) if n and before > 0 else float("nan"),
            "response_hz": float((t >= 0).sum() / (n * after)) if n and after > 0 else float("nan"),
            "peak_hz": peak_hz, "peak_latency_ms": latency}


@processor(BLOCK_NAME, inputs={"spikes": SpikeData, "events": EventData}, outputs={"table": TableData},
           params=PsthParams, category="Events", window=BLOCK_NAME)
def psth(p: PsthParams, **inputs) -> TableData:
    """Spike counts of each unit around the events (peri-stimulus time histogram), as a table per bin or
    per unit. Double-click to see the raster and the histogram next to the settings."""
    x: SpikeData = inputs["spikes"]
    ev: EventData = inputs["events"]
    edges = bin_edges(p.before, p.after, p.bin_ms)
    idx = ev.select(split_list(p.labels))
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
    history = list(x.history) + [{"op": BLOCK_NAME, "trials": int(len(onsets)), "units": len(units), **to_dict(p)}]
    view = PsthView(units=[u[0] for u in units], bin_edges=edges, trial_labels=[str(s) for s in labels],
                    spike_unit=np.concatenate(s_unit), spike_trial=np.concatenate(s_trial),
                    spike_time=np.concatenate(s_time), unit_channel=[u[1] for u in units],
                    unit_cluster=[u[2] for u in units])

    groups = [[s] for s in view.labels()] if p.split_labels else [None]
    per_unit = p.rows == PER_UNIT
    keys = (("unit", "channel", "cluster", "label", "trials", "spikes", "baseline_hz", "response_hz", "peak_hz",
             "peak_latency_ms") if per_unit else
            ("unit", "channel", "cluster", "label", "bin_start", "bin_end", "count", "trials", "rate_hz"))
    cols = {k: [] for k in keys}
    size = view.bin_size
    for u, (name, ch, k, _) in enumerate(units):
        for g in groups:
            label = g[0] if g else "all"
            if per_unit:
                row = dict(unit=name, channel=ch, cluster=k, label=label,
                           **unit_summary(view, u, g, float(p.before), float(p.after)))
                for key in keys:
                    cols[key].append(row[key])
                continue
            counts, n = view.histogram(u, g)
            nb = len(counts)
            cols["unit"] += [name] * nb
            cols["channel"] += [ch] * nb
            cols["cluster"] += [k] * nb
            cols["label"] += [label] * nb
            cols["bin_start"] += list(np.round(edges[:-1], 9))
            cols["bin_end"] += list(np.round(edges[1:], 9))
            cols["count"] += [int(c) for c in counts]
            cols["trials"] += [n] * nb
            cols["rate_hz"] += list(counts / (n * size) if n else counts * 0.0)
    if not isinstance(x, ClusterData) or p.unit_mode != "per cluster":
        del cols["cluster"]
    table = TableData.from_columns(cols, source=dict(x.source, name=BLOCK_NAME), history=history)
    return attach_plot(table, view)
