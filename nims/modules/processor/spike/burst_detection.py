"""Block: Burst detection — stretches of closely spaced spikes of each unit (nims/modlib/internal/spike/bursts.py).

Input: spikes (Spikes, or Clusters for one search per sorted unit; units are named and chosen as in PSTH: "5" =
channel, "5/1" = channel / cluster, "per channel" pools the clusters of a channel).
Method:
  * Max interval (NeuroExplorer): a burst starts at an interval ≤ `Start: interval ≤`, goes on while intervals
    are ≤ `End: interval ≤`; bursts closer than `Join bursts closer than` are joined; shorter than `Shortest
    burst` or with fewer than `Fewest spikes` spikes are dropped.
  * Poisson surprise (Legéndy & Salcman 1985): bursts that a randomly (Poisson) firing unit at the same mean
    rate would make with a chance below 10^−`Surprise at least` — no limits in ms, each unit's own rate counts.
With "Leave out artifacts" a burst that overlaps a bad interval is dropped.

Double-click the block: its settings next to the spikes of one unit over time (ticks) with its bursts shaded,
and below each spike's interval to the next (log scale; spikes in bursts coloured); every change redraws.

Outputs:
  * table — `Table rows`: per unit (summary): unit, channel (, cluster, unit_label), spikes, bursts,
    bursts_per_min, mean_duration_ms, mean_spikes, mean_intra_rate_hz, pct_spikes_in_bursts; or per burst:
    unit, channel (, cluster, unit_label), burst (1, 2 …), start_s, end_s, duration_ms, spikes, mean_isi_ms,
    intra_rate_hz, surprise (Poisson surprise only).
  * events — one event per burst at its first spike, labelled "burst <unit>", on the unit's channel, lasting the burst (Epochs, PSTH,
    Event view take it).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from nims.api import (EventData, SpikeData, TableData, attach_plot, in_intervals, param, processor, to_dict,
                      warn)
from nims.modlib.internal.spike.bursts import max_interval_bursts, poisson_surprise_bursts
from nims.modlib.internal.spike.curation import duration_s
from nims.modlib.internal.spike.train_units import UNIT_MODES, get_units, per_cluster, unit_columns, units_pick

BLOCK_NAME = "Burst detection"
MAX_INTERVAL, SURPRISE = "Max interval", "Poisson surprise"
METHODS = [MAX_INTERVAL, SURPRISE]
SUMMARY, PER_BURST = "per unit (summary)", "per burst"
ROWS = [SUMMARY, PER_BURST]


@dataclass
class BurstDetectionParams:
    method: str = param(MAX_INTERVAL, label="Method", choices=METHODS,
                        help="Max interval: limits in ms you choose; Poisson surprise: against the unit's own rate")
    max_start_ms: float = param(10.0, label="Start: interval ≤ (ms)", min=0.01, decimals=3,
                                help="A burst starts at an interval this short or shorter",
                                show=lambda p: p.method == MAX_INTERVAL)
    max_end_ms: float = param(20.0, label="End: interval ≤ (ms)", min=0.01, decimals=3,
                              help="The burst goes on while intervals are this short or shorter",
                              show=lambda p: p.method == MAX_INTERVAL)
    min_gap_ms: float = param(50.0, label="Join bursts closer than (ms)", min=0.0, decimals=3,
                              show=lambda p: p.method == MAX_INTERVAL)
    min_duration_ms: float = param(0.0, label="Shortest burst (ms)", min=0.0, decimals=3,
                                   show=lambda p: p.method == MAX_INTERVAL)
    min_surprise: float = param(3.0, label="Surprise at least", min=0.0, decimals=2,
                                help="−log10 of the chance under random firing: 3 = 1 in 1000",
                                show=lambda p: p.method == SURPRISE)
    min_spikes: int = param(3, label="Fewest spikes", min=2, max=100000)
    units: str = param("", label="Units",
                       help="Only these units: channels (5) or channel / cluster (5/1); nothing chosen = all",
                       pick=units_pick())
    unit_mode: str = param("per cluster", label="Clusters", choices=UNIT_MODES,
                           help="Clusters input: one unit per cluster, or pool the clusters of each channel")
    reject_bad: bool = param(True, label="Leave out artifacts", help="Drop bursts that overlap a bad interval")
    rows: str = param(SUMMARY, label="Table rows", choices=ROWS,
                      help="One row per unit (bursts per minute, mean length, …) or one row per burst")


@dataclass
class BurstView:
    """What the window draws (attached to the output table): each unit's spikes and bursts."""
    units: list
    labels: list
    times: list                                    # sorted spike times (s) per unit
    bursts: list                                   # [(start_s, end_s)] per unit
    in_burst: list                                 # bool per spike, per unit
    span: tuple = (0.0, 1.0)                       # the recording (s)
    texts: list = field(default_factory=list)


def find_bursts(t: np.ndarray, p: BurstDetectionParams, rate: float | None = None) -> list[tuple[int, int, float]]:
    if p.method == SURPRISE:
        return poisson_surprise_bursts(t, p.min_surprise, p.min_spikes, rate=rate)
    if p.max_end_ms < p.max_start_ms:
        raise ValueError(f"{BLOCK_NAME}: 'End: interval ≤' must be at least 'Start: interval ≤'.")
    return max_interval_bursts(t, p.max_start_ms / 1000, p.max_end_ms / 1000, p.min_gap_ms / 1000,
                               p.min_duration_ms / 1000, p.min_spikes)


def _overlaps(a: float, b: float, bad) -> bool:
    eps = 8 * np.finfo(float).eps * max(1.0, abs(a), abs(b))   # rounding of t0 + i / fs, as in in_intervals
    return any(a < hi - eps and b > lo + eps for lo, hi in bad)


def _merge(bad) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for a, b in sorted((float(a), float(b)) for a, b in bad if b > a):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def clean_bursts(t: np.ndarray, p: BurstDetectionParams, bad, good_s: float) -> tuple[list, np.ndarray]:
    """Bursts found in each clean stretch between bad intervals on its own (spikes inside them left out first, so
    artifact spikes neither join a burst nor change the unit's rate); indices into `t`. Also the clean-spike mask."""
    clean = ~in_intervals(t, bad)
    rate = clean.sum() / good_s if good_s > 0 else None
    stretch = np.searchsorted(np.array([a for a, _ in bad], float), t, side="right")   # bad intervals before it
    found = []
    for k in np.unique(stretch[clean]):
        idx = np.flatnonzero(clean & (stretch == k))
        found += [(int(idx[a]), int(idx[b]), s) for a, b, s in find_bursts(t[idx], p, rate)]
    return found, clean


@processor(BLOCK_NAME, inputs={"spikes": SpikeData}, outputs={"table": TableData, "events": EventData},
           params=BurstDetectionParams, window=BLOCK_NAME)
def burst_detection(p: BurstDetectionParams, **inputs) -> dict:
    """Bursts of each unit (max interval or Poisson surprise), as a table and as events."""
    x = inputs.get("spikes")
    units = get_units(x, p.unit_mode, p.units, BLOCK_NAME, skip_bad=p.reject_bad)
    labelled = per_cluster(x, p.unit_mode)
    bad = _merge(x.bad_intervals) if p.reject_bad else []
    dur = duration_s(x)
    span = (float(x.t0), float(x.t0 + dur)) if dur > 0 else (0.0, 1.0)
    good_s = dur - sum(max(0.0, min(b, span[1]) - max(a, span[0])) for a, b in bad) if dur > 0 else dur
    minutes = good_s / 60.0                                 # the clean time
    per_unit, found_all, dropped, cleans = [], [], 0, []
    for u in units:
        found = []
        if bad:
            candidates, clean = clean_bursts(u.times, p, bad, good_s)
        else:
            candidates, clean = find_bursts(u.times, p), np.ones(len(u.times), bool)
        for a, b, s in candidates:
            if bad and _overlaps(u.times[a], u.times[b], bad):
                dropped += 1
                continue
            found.append((a, b, s))
        per_unit.append(found)
        cleans.append(clean)
        found_all += found
    if dropped:
        warn(f"{BLOCK_NAME}: {dropped} burst(s) overlapping bad intervals were left out")

    texts, ev_t, ev_d, ev_l, ev_c = [], [], [], [], []
    summary = unit_columns(units, labelled)
    for k in ("spikes", "bursts", "bursts_per_min", "mean_duration_ms", "mean_spikes", "mean_intra_rate_hz",
              "pct_spikes_in_bursts"):
        summary[k] = []
    rows = {"burst": [], "start_s": [], "end_s": [], "duration_ms": [], "spikes": [], "mean_isi_ms": [],
            "intra_rate_hz": [], "surprise": []}
    repeat = []
    in_burst = []
    for u, found, clean in zip(units, per_unit, cleans):
        t = u.times
        n_clean = int(clean.sum())                          # spikes inside bad intervals do not count
        inside = np.zeros(len(t), bool)
        durs, counts, rates = [], [], []
        for i, (a, b, s) in enumerate(found, start=1):
            inside[a:b + 1] = True
            d, n = float(t[b] - t[a]), b - a + 1
            durs.append(d * 1000)
            counts.append(n)
            rates.append((n - 1) / d if d > 0 else float("nan"))
            rows["burst"].append(i)
            rows["start_s"].append(float(t[a]))
            rows["end_s"].append(float(t[b]))
            rows["duration_ms"].append(d * 1000)
            rows["spikes"].append(n)
            rows["mean_isi_ms"].append(d * 1000 / (n - 1))
            rows["intra_rate_hz"].append(rates[-1])
            rows["surprise"].append(round(s, 3) if np.isfinite(s) else float("nan"))
            ev_t.append(float(t[a]))
            ev_d.append(d)
            ev_l.append(f"burst {u.name}")
            ev_c.append(u.channel)
        repeat.append(len(found))
        in_burst.append(inside)
        nb = len(found)
        summary["spikes"].append(n_clean)
        summary["bursts"].append(nb)
        summary["bursts_per_min"].append(nb / minutes if minutes > 0 else float("nan"))
        summary["mean_duration_ms"].append(float(np.mean(durs)) if nb else float("nan"))
        summary["mean_spikes"].append(float(np.mean(counts)) if nb else float("nan"))
        summary["mean_intra_rate_hz"].append(float(np.nanmean(rates)) if nb else float("nan"))
        summary["pct_spikes_in_bursts"].append(100.0 * inside.sum() / n_clean if n_clean else float("nan"))
        head = f"{u.name} ({u.label})" if u.label else u.name
        texts.append(f"{head}: {n_clean} spikes · {nb} bursts"
                     + (f" · {summary['bursts_per_min'][-1]:.2f} / min · mean {summary['mean_duration_ms'][-1]:.1f} ms, "
                        f"{summary['mean_spikes'][-1]:.1f} spikes · {summary['pct_spikes_in_bursts'][-1]:.1f} % of "
                        f"spikes in bursts" if nb else ""))

    step = {"op": BLOCK_NAME, "units": len(units), "bursts": len(found_all), **to_dict(p)}
    history = list(x.history) + [step]
    if p.rows == PER_BURST:
        cols = unit_columns(units, labelled, repeat)
        cols.update(rows)
        if p.method != SURPRISE:
            del cols["surprise"]
    else:
        cols = summary
    table = TableData.from_columns(cols, ids=[c for c in ("unit", "burst") if c in cols],
                                   info=["channel", "start_s", "end_s"],
                                   source=dict(x.source, name=BLOCK_NAME), history=history)
    events = EventData(times=np.array(ev_t), labels=ev_l, durations=np.array(ev_d), channels=ev_c,
                       source=dict(x.source, name=BLOCK_NAME), history=history)
    view = BurstView(units=[u.name for u in units], labels=[u.label for u in units], times=[u.times for u in units],
                     bursts=[[(float(u.times[a]), float(u.times[b])) for a, b, _ in f] for u, f in zip(units, per_unit)],
                     in_burst=in_burst, span=span, texts=texts)
    return {"table": attach_plot(table, view), "events": events}
