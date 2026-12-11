"""Block: Spike-triggered average — the average signal (e.g. LFP or EMG) around the spikes of each unit.

Inputs: spikes (Spikes, or Clusters for one average per sorted unit) and a continuous signal. For every
spike of a unit the signal is cut from `before` s before to `after` s after the spike and the pieces are
averaged: mean, standard error (SEM) and the number of spikes used.

  * Units: as in the PSTH block — with Spikes every channel that has spikes is a unit ("5"); with Clusters
    each cluster is a unit ("5/0", "5/1"), or "per channel" pools the clusters of a channel. Unclustered
    spikes (cluster -1) are left out per cluster. `Units` keeps only some (ticked in the block window).
  * Signal channels: every channel of the signal (bad channels left out), the spike's own channel only
    (the signal must have that channel id), or the channels ticked in the block window.
  * Spikes whose window runs off the start or end of the signal are skipped; with "Skip spikes near
    artifacts" also those whose window overlaps a bad interval of the signal.
  * "Limit spikes per unit" averages a random subset of each unit's spikes (faster for big units); the
    same seed always picks the same spikes.
  * The spikes and the signal may have different sampling rates: spike times are matched to the signal's
    own clock (its fs and start time). They must come from the same recording (same time axis).
  * Baseline "mean before the spike" subtracts from each average its mean over the time before the spike.

Double-click the block: its settings next to the average of one unit on one signal channel (mean with a
± SEM band, time 0 = spike dashed), or every unit on that channel in its own colour ("Compare units");
every change of a setting redraws at once.

Output: table — `Table rows` chooses what one row is:
  * per unit × channel (summary): unit, channel (of the spike) (, cluster, unit_label = curation label),
    signal_channel, n_spikes, peak (by `Peak`: max / min / abs), peak_latency_s (s from the spike).
  * per sample (mean ± SEM): the same unit / channel columns and n_spikes, then time_s (from the spike),
    mean, sem — the whole averaged waveform, e.g. to plot or save it.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass, field

import numpy as np

from nims.api import signal_bytes
from nims.api import (ClusterData, Pick, SignalData, SpikeData, TableData, attach_plot, channel_options, param,
                      processor, split_list, to_dict, warn)
from nims.modlib.internal.spike.train_units import UNIT_MODES, get_units, units_pick
from nims.modlib.internal.spike.triggered_average import (POLARITIES, peak_of, triggered_average, usable_windows,
                                                          window_samples, window_starts)

BLOCK_NAME = "Spike-triggered average"
CHANNEL_MODES = ["all", "the spike's own channel", "chosen"]
BASELINES = ["none", "mean before the spike"]
SUMMARY, PER_SAMPLE = "per unit × channel (summary)", "per sample (mean ± SEM)"
ROWS = [SUMMARY, PER_SAMPLE]


@dataclass
class StaPlot:
    """What the block window draws: the average of every unit on the averaged signal channels."""
    t: np.ndarray                     # (n,) s from the spike
    units: list                       # unit names
    labels: list                      # curation label of each unit ("" for plain spikes)
    n_spikes: list                    # spikes averaged per unit
    channels: list                    # signal channel ids (rows of mean / sem)
    channel_labels: list              # "3 (LFP3)" for the picker
    mean: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0)))  # (units, channels, n); NaN: not averaged
    sem: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0)))
    peaks: dict = field(default_factory=dict)  # (unit, row) -> (peak, latency s), as in the table
    polarity: str = "abs"

    @property
    def n_units(self) -> int:
        return len(self.units)

    def rows_of(self, u: int) -> list[int]:
        """Channel rows where unit `u` has an average."""
        if not 0 <= u < self.mean.shape[0]:
            return []
        return [r for r in range(self.mean.shape[1]) if np.isfinite(self.mean[u, r]).any()]


@dataclass
class SpikeTriggeredAverageParams:
    before: float = param(0.05, label="Before (s)", min=0.0, decimals=4, help="Signal time before each spike")
    after: float = param(0.05, label="After (s)", min=0.0, decimals=4, help="Signal time after each spike")
    channel_mode: str = param("all", label="Signal channels", choices=CHANNEL_MODES,
                              help="Average every signal channel (bad ones left out), only the channel the "
                                   "spike was found on, or the chosen channels")
    channels: str = param("", label="Channels", help="Signal channels to average",
                          pick=Pick("many", channel_options("signal"), empty="(choose)"),
                          show=lambda p: p.channel_mode == "chosen")
    units: str = param("", label="Units",
                       help="Only these units: channels (5) or channel / cluster (5/1); nothing chosen = all",
                       pick=units_pick())
    unit_mode: str = param("per cluster", label="Clusters", choices=UNIT_MODES,
                           help="Clusters input: one unit per cluster, or pool the clusters of each channel")
    reject_bad: bool = param(True, label="Skip spikes near artifacts",
                             help="Skip spikes whose window overlaps a bad interval of the signal")
    limit: bool = param(False, label="Limit spikes per unit",
                        help="Average a random subset of each unit's spikes (faster for big units)")
    max_spikes: int = param(5000, label="Spikes per unit", min=1, help="Spikes averaged per unit at most",
                            show=lambda p: p.limit)
    seed: int = param(0, label="Random seed", min=0, help="The same seed picks the same spikes",
                      show=lambda p: p.limit)
    baseline: str = param("none", label="Baseline", choices=BASELINES,
                          help="Subtract each average's mean over the time before the spike")
    polarity: str = param("abs", label="Peak", choices=POLARITIES,
                          help="Peak in the table: max = most positive, min = most negative, abs = largest in size")
    rows: str = param(SUMMARY, label="Table rows", choices=ROWS,
                      help="One row per unit and signal channel (spikes, peak, latency) or one row per sample "
                           "of each average (mean, SEM)")


def _signal_rows(sig: SignalData, p) -> list[int]:
    """Signal rows for the "all" / "chosen" modes."""
    if p.channel_mode == "chosen":
        wanted = split_list(p.channels)
        if not wanted:
            raise ValueError(f"{BLOCK_NAME}: no signal channel chosen (open the block and tick channels).")
        names = [str(c) for c in sig.channels]
        unknown = [c for c in wanted if c not in names]
        if unknown:
            raise ValueError(f"{BLOCK_NAME}: the signal has no channel {', '.join(unknown)}. "
                             f"Channels: {', '.join(names) or '-'}")
        return sorted({names.index(c) for c in wanted})
    bad = {str(c) for c in sig.bad_channels}
    rows = [r for r, c in enumerate(sig.channels) if str(c) not in bad]
    if not rows:
        raise ValueError(f"{BLOCK_NAME}: every signal channel is marked bad (choose the channels instead).")
    return rows


def _own_row(sig: SignalData, ch) -> int:
    names = [str(c) for c in sig.channels]
    return names.index(str(ch)) if str(ch) in names else -1


def _group(x: SpikeData, ch, k: int) -> str:
    if k >= 0:
        return x.group_of(ch, k)
    return ", ".join(sorted({x.group_of(ch, j) for j in x.cluster_ids(ch)})) or "unsorted"


def _subset(idx: np.ndarray, name: str, p) -> np.ndarray:
    if not p.limit or len(idx) <= int(p.max_spikes):
        return idx
    rng = np.random.default_rng([int(p.seed), zlib.crc32(name.encode())])
    return np.sort(rng.choice(idx, int(p.max_spikes), replace=False))


def memory(p: SpikeTriggeredAverageParams, inputs) -> int:
    """Bytes needed: the snippets around the spikes (float64) for the channels used, and their average."""
    sig, spikes = inputs.get("signal"), inputs.get("spikes")
    n_sp = spikes.n_spikes if spikes is not None else 0
    if p.limit:
        n_sp = min(n_sp, int(p.max_spikes) * max(1, len(np.unique(spikes.spike_channel)) if n_sp else 1))
    width = int(round((p.before + p.after) * sig.fs)) + 1
    return 16 * n_sp * sig.n_channels * width + int(0.2 * signal_bytes(sig))


@processor(BLOCK_NAME, inputs={"spikes": SpikeData, "signal": SignalData}, outputs={"table": TableData},
           params=SpikeTriggeredAverageParams, window=BLOCK_NAME, memory=memory)
def spike_triggered_average(p: SpikeTriggeredAverageParams, **inputs) -> TableData:
    """Average the signal around the spikes of each unit (mean ± SEM, time 0 = spike)."""
    x: SpikeData = inputs.get("spikes")
    sig: SignalData = inputs.get("signal")
    if not isinstance(sig, SignalData) or sig.data.ndim != 2 or not sig.n_samples or not sig.fs:
        raise ValueError(f"{BLOCK_NAME}: connect a continuous signal (e.g. the LFP or EMG) to 'signal'.")
    fs = float(sig.fs)
    n_pre, n = window_samples(p.before, p.after, fs)
    if n < 1:
        raise ValueError(f"{BLOCK_NAME}: the window is shorter than one sample (set Before / After).")
    units = get_units(x, p.unit_mode, p.units, BLOCK_NAME, skip_bad=p.reject_bad)
    times = x.peak_times
    t_sig = (sig.t0, sig.t0 + sig.n_samples / fs)
    if len(times) and (times.max() < t_sig[0] or times.min() > t_sig[1]):
        raise ValueError(f"{BLOCK_NAME}: the spikes ({times.min():.3f} – {times.max():.3f} s) are outside the "
                         f"signal ({t_sig[0]:.3f} – {t_sig[1]:.3f} s); connect a signal of the same recording.")

    own = p.channel_mode == "the spike's own channel"
    if own:
        missing = sorted({str(u.channel) for u in units if _own_row(sig, u.channel) < 0})
        if missing:
            warn(f"{BLOCK_NAME}: the signal has no channel {', '.join(missing)}; those units were skipped")
        units = [u for u in units if _own_row(sig, u.channel) >= 0]
        if not units:
            raise ValueError(f"{BLOCK_NAME}: none of the spike channels is in the signal "
                             f"(signal channels: {', '.join(map(str, sig.channels)) or '-'}).")
        out_rows = sorted({_own_row(sig, u.channel) for u in units})
    else:
        out_rows = _signal_rows(sig, p)

    bad = sig.bad_intervals if p.reject_bad else None
    results, empty, n_edge, n_bad = [], [], 0, 0
    for u in units:
        starts = window_starts(u.times, sig.t0, fs, n_pre)
        keep, edge, on_bad = usable_windows(starts, n, sig.n_samples, sig.t0, fs, bad)
        n_edge, n_bad = n_edge + edge, n_bad + on_bad
        idx = _subset(np.flatnonzero(keep), u.name, p)
        if not len(idx):
            empty.append(u.name)
            continue
        rows = [_own_row(sig, u.channel)] if own else out_rows
        mean, sem = triggered_average(sig.data, rows, starts[idx], n)
        results.append((u, rows, mean, sem, len(idx)))
    if n_edge:
        warn(f"{BLOCK_NAME}: {n_edge} spike(s) too close to the start / end of the signal were skipped")
    if n_bad:
        warn(f"{BLOCK_NAME}: {n_bad} spike(s) near a bad interval were skipped")
    if empty:
        warn(f"{BLOCK_NAME}: no usable spikes for unit(s) {', '.join(empty)}; left out")
    if not results:
        raise ValueError(f"{BLOCK_NAME}: no spike left to average (check the window, the bad intervals and "
                         f"that the spikes and the signal come from the same recording).")

    shape = (len(results), len(out_rows), n)
    data = np.full(shape, np.nan, np.float32)
    sems = np.full(shape, np.nan, np.float32)
    for i, (_, rows, mean, sem, _) in enumerate(results):
        if p.baseline == "mean before the spike" and n_pre > 0:
            mean = mean - mean[:, :n_pre].mean(axis=1, keepdims=True)
        cols = [out_rows.index(r) for r in rows]
        data[i, cols] = mean
        sems[i, cols] = sem
    if p.baseline == "mean before the spike" and n_pre < 1:
        warn(f"{BLOCK_NAME}: no time before the spike (Before = 0), baseline not applied")

    clusters = isinstance(x, ClusterData)
    groups = [_group(x, u.channel, u.cluster) if clusters else "" for u, *_ in results]
    t = (np.arange(n) - n_pre) / fs
    peaks = {(i, out_rows.index(r)): peak_of(data[i, out_rows.index(r)], t, p.polarity)
             for i, (_, rows, *_rest) in enumerate(results) for r in rows}

    per_sample = p.rows == PER_SAMPLE
    keys = ["unit", "channel", "cluster", "unit_label", "signal_channel", "n_spikes"]
    keys += ["time_s", "mean", "sem"] if per_sample else ["peak", "peak_latency_s"]
    cols = {k: [] for k in keys}
    t_col = list(np.round(t, 9))
    m = n if per_sample else 1
    for i, (u, rows, _, _, count) in enumerate(results):
        for r in rows:
            j = out_rows.index(r)
            cols["unit"] += [u.name] * m
            cols["channel"] += [u.channel] * m
            cols["cluster"] += [u.cluster] * m
            cols["unit_label"] += [groups[i]] * m
            cols["signal_channel"] += [sig.channels[r]] * m
            cols["n_spikes"] += [int(count)] * m
            if per_sample:
                cols["time_s"] += t_col
                cols["mean"] += data[i, j].astype(np.float64).tolist()
                cols["sem"] += sems[i, j].astype(np.float64).tolist()
            else:
                peak, lat = peaks[(i, j)]
                cols["peak"].append(peak)
                cols["peak_latency_s"].append(round(lat, 9))
    if not clusters or p.unit_mode != "per cluster":
        del cols["cluster"]
    if not clusters:
        del cols["unit_label"]

    step = {"op": BLOCK_NAME, "units": len(results), "spikes": int(sum(r[4] for r in results)),
            "spike_source": x.source.get("name", ""), **to_dict(p)}
    table = TableData.from_columns(cols, ids=[c for c in ("unit", "signal_channel", "time_s") if c in cols],
                                   info=["channel", "n_spikes"], source=dict(sig.source, name=BLOCK_NAME),
                                   history=list(sig.history) + [step])
    plot = StaPlot(t=t, units=[r[0].name for r in results], labels=groups, n_spikes=[int(r[4]) for r in results],
                   channels=[sig.channels[r] for r in out_rows],
                   channel_labels=[sig.channel_label(r) for r in out_rows], mean=data, sem=sems, peaks=peaks,
                   polarity=p.polarity)
    return attach_plot(table, plot)
