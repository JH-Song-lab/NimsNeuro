"""Block: Correlogram — when the spikes of a unit (auto) or of a second unit (cross) occur around each spike.

Input: spikes (Spikes, or Clusters for sorted units; units are named and chosen as in PSTH: "5" = channel,
"5/1" = channel / cluster, "per channel" pools the clusters of a channel).

  * Auto (each unit): for every spike of a unit, the time to each of its other spikes within ±`Window` ms,
    counted in bins of `Bin size` ms (the zero lag of a spike with itself is left out). A clean single unit
    has an empty dip around 0 as wide as its refractory period; rhythmic firing shows side peaks.
  * Cross (unit pairs): for every spike of unit A, the time to each spike of unit B (lag = B − A: positive
    = B fires after A). `Pairs` picks the pairs ("5/0 × 5/1"); nothing chosen = every pair of the chosen
    units. A sharp peak at 0 means the two units are (partly) the same neuron, an offset peak a connection.
The bins are centred on 0 (one bin straddles zero lag); the window is rounded to whole bins.
`Scale` "rate (Hz)" divides the counts by (spikes of the reference unit × bin size): the firing rate of the
other unit around a reference spike. "Leave out artifacts" ignores spikes inside bad intervals.

Double-click the block: its settings next to the correlogram of one unit / pair (picked in a list) or of all
of them side by side, ± the refractory period shaded and zero lag dashed; every change redraws at once.

Output: table — `Table rows` chooses what one row is:
  * per unit / pair (summary): unit(s), channel(s) (, cluster(s), unit_label(s)), spikes, lags_in_window,
    peak_lag_ms (centre of the fullest bin), close_pairs (spike pairs closer than the refractory period),
    close_pct (% of the spikes of the smaller unit).
  * per lag bin: unit(s), channel(s) (, cluster(s), unit_label(s)), lag_start_ms / lag_end_ms / lag_ms (bin
    centre), count (, rate_hz).
Pairs have the columns pair, unit_a, unit_b, channel_a, channel_b (, cluster_a/_b, unit_label_a/_b).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nims.api import Pick, SpikeData, TableData, attach_plot, param, processor, split_list, to_dict
from nims.modlib.internal.spike.spike_train import centred_correlogram, count_within
from nims.modlib.internal.spike.train_units import (PAIR_SEP, UNIT_MODES, UnitPlot, all_pairs, get_units,
                                                    item_head, pair_name, pair_options, per_cluster, unit_columns,
                                                    units_pick)

BLOCK_NAME = "Correlogram"
AUTO, CROSS = "Auto (each unit)", "Cross (unit pairs)"
SCALES = ["counts", "rate (Hz)"]
MAX_PAIRS = 2000
SUMMARY, PER_LAG = "per unit / pair (summary)", "per lag bin"
ROWS = [SUMMARY, PER_LAG]


@dataclass
class CorrelogramParams:
    kind: str = param(AUTO, label="Correlogram", choices=[AUTO, CROSS],
                      help="Auto: each unit against itself; Cross: pairs of units")
    bin_ms: float = param(1.0, label="Bin size (ms)", min=0.001, decimals=3, help="Width of each bin")
    window_ms: float = param(50.0, label="Window ± (ms)", min=0.01, decimals=3,
                             help="Lags from -window to +window are counted")
    scale: str = param("counts", label="Scale", choices=SCALES,
                       help="counts, or rate (Hz) = counts / (reference spikes × bin size)")
    refractory_ms: float = param(1.5, label="Refractory period (ms)", min=0.0, decimals=3,
                                 help="Shaded around 0; spike pairs closer than this are counted (close_pairs)")
    units: str = param("", label="Units",
                       help="Only these units: channels (5) or channel / cluster (5/1); nothing chosen = all",
                       pick=units_pick())
    pairs: str = param("", label="Pairs", help="Unit pairs for cross-correlograms; nothing chosen = every pair "
                                               "of the chosen units",
                       pick=Pick("many", lambda inputs, p: pair_options(inputs, p), empty="all pairs",
                                 all_toggle=True),
                       show=lambda p: p.kind == CROSS)
    unit_mode: str = param("per cluster", label="Clusters", choices=UNIT_MODES,
                           help="Clusters input: one unit per cluster, or pool the clusters of each channel")
    reject_bad: bool = param(True, label="Leave out artifacts", help="Ignore spikes inside bad intervals")
    rows: str = param(SUMMARY, label="Table rows", choices=ROWS,
                      help="One row per unit / pair (peak lag, close pairs, …) or one row per unit / pair and lag bin")


def _drop_bad(units, bad):
    if not bad:
        return
    for u in units:
        m = np.zeros(len(u.times), bool)
        for a, b in bad:
            m |= (u.times >= a) & (u.times < b)
        u.times = u.times[~m]


def _pairs(p, x, chosen) -> list:
    """[(unit A, unit B)]: the picked pairs (against every unit of the input), or all pairs of `chosen`."""
    picked = split_list(p.pairs)
    if not picked:
        return [(a, b) for a, b in all_pairs(chosen)]
    every = {u.name: u for u in get_units(x, p.unit_mode, "", BLOCK_NAME, skip_bad=p.reject_bad)}
    for u in chosen:
        every[u.name] = u
    out, unknown = [], []
    for item in picked:
        parts = [s.strip() for s in item.split(PAIR_SEP.strip())]
        if len(parts) != 2 or parts[0] not in every or parts[1] not in every:
            unknown.append(item)
        else:
            out.append((every[parts[0]], every[parts[1]]))
    if unknown:
        raise ValueError(f"{BLOCK_NAME}: unknown pair(s) {', '.join(unknown)}. "
                         f"Units: {', '.join(list(every)[:40]) or '-'}")
    return out


@processor(BLOCK_NAME, inputs={"spikes": SpikeData}, outputs={"table": TableData}, params=CorrelogramParams,
           window=BLOCK_NAME)
def correlogram_block(p: CorrelogramParams, **inputs) -> TableData:
    """Auto-correlogram of each unit, or cross-correlograms of unit pairs."""
    x = inputs.get("spikes")
    units = get_units(x, p.unit_mode, p.units, BLOCK_NAME, skip_bad=p.reject_bad)
    cross = p.kind == CROSS
    if cross:
        pairs = _pairs(p, x, units)
        if not pairs:
            raise ValueError(f"{BLOCK_NAME}: cross-correlograms need at least two units "
                             f"(found {len(units)}: {', '.join(u.name for u in units)}).")
        if len(pairs) > MAX_PAIRS:
            raise ValueError(f"{BLOCK_NAME}: {len(pairs)} pairs is too many (at most {MAX_PAIRS}); "
                             "choose fewer units or pairs.")
    else:
        pairs = [(u, None) for u in units]
    bad = [list(iv) for iv in x.bad_intervals] if p.reject_bad else []
    _drop_bad({id(u): u for pr in pairs for u in pr if u is not None}.values(), bad)

    edges, rows = None, []
    try:
        for a, b in pairs:
            edges, c = centred_correlogram(a.times, None if b is None else b.times, float(p.bin_ms),
                                           float(p.window_ms))
            rows.append(c)
    except ValueError as e:
        raise ValueError(f"{BLOCK_NAME}: {e}.") from None
    counts = np.stack(rows).astype(float)
    bin_s = float(edges[1] - edges[0]) / 1000.0
    rate = p.scale == "rate (Hz)"
    n_ref = np.array([len(a.times) for a, _ in pairs], float)
    with np.errstate(divide="ignore", invalid="ignore"):
        hz = counts / (np.where(n_ref > 0, n_ref, np.nan)[:, None] * bin_s)
    ref = float(p.refractory_ms)
    centres = (edges[:-1] + edges[1:]) / 2

    labelled = per_cluster(x, p.unit_mode)
    names, texts = [], []
    s = {"close_pairs": [], "close_pct": [], "lags_in_window": [], "peak_lag_ms": []}
    for (a, b), c in zip(pairs, counts):
        if b is None:
            names.append(a.name)
            close = count_within(a.times, None, ref) // 2 if ref > 0 else 0
            smaller = len(a.times)
        else:
            names.append(pair_name(a.name, b.name))
            close = count_within(a.times, b.times, ref) if ref > 0 else 0
            smaller = min(len(a.times), len(b.times))
        pct = 100.0 * close / smaller if smaller else float("nan")
        s["close_pairs"].append(int(close))
        s["close_pct"].append(pct)
        s["lags_in_window"].append(int(c.sum()))
        s["peak_lag_ms"].append(float(centres[int(np.argmax(c))]) if c.sum() else float("nan"))
        spikes = f"{len(a.times)} spikes" if b is None else f"{len(a.times)} / {len(b.times)} spikes"
        head = item_head(names[-1], a.label, "" if b is None else (b.label or "-"))
        texts.append(f"{head}: {spikes} · {int(c.sum())} lags in window · {close} pairs within ±{ref:g} ms"
                     + (f" ({pct:.2f} %)" if smaller else ""))

    step = {"op": BLOCK_NAME, "items": len(pairs), **to_dict(p)}
    history = list(x.history) + [step]
    plot = UnitPlot(measure="ccg" if cross else "acg", title="Cross-correlogram" if cross else "Auto-correlogram",
                    items=names, edges=edges, values=hz if rate else counts, texts=texts,
                    labels=[a.label for a, _ in pairs], band=(-ref, ref) if ref > 0 else None, zero_line=True,
                    x_label="Lag", x_units="ms", y_label="Rate" if rate else "Count", y_units="Hz" if rate else "")

    nb = len(edges) - 1
    if cross:
        cols = {"pair": [], "unit_a": [], "unit_b": [], "channel_a": [], "channel_b": []}
        if labelled:
            cols.update(cluster_a=[], cluster_b=[], unit_label_a=[], unit_label_b=[])
        for (a, b), name in zip(pairs, names):
            cols["pair"].append(name)
            for k, u in (("a", a), ("b", b)):
                cols[f"unit_{k}"].append(u.name)
                cols[f"channel_{k}"].append(u.channel)
                if labelled:
                    cols[f"cluster_{k}"].append(u.cluster)
                    cols[f"unit_label_{k}"].append(u.label)
        summary = dict(cols, spikes_a=[len(a.times) for a, _ in pairs], spikes_b=[len(b.times) for _, b in pairs])
    else:
        cols = unit_columns(units, labelled)
        summary = dict(cols, spikes=[len(u.times) for u in units])
    summary.update(s)
    if p.rows == PER_LAG:
        table = {k: [v for v in vals for _ in range(nb)] for k, vals in cols.items()}
        table["lag_start_ms"] = list(np.round(np.tile(edges[:-1], len(pairs)), 9))
        table["lag_end_ms"] = list(np.round(np.tile(edges[1:], len(pairs)), 9))
        table["lag_ms"] = list(np.round(np.tile(centres, len(pairs)), 9))
        table["count"] = counts.astype(int).ravel().tolist()
        if rate:
            table["rate_hz"] = hz.ravel().tolist()
    else:
        table = summary
    out = TableData.from_columns(table, ids=[c for c in ("unit", "lag_start_ms") if c in table],
                                 info=["channel", "lag_end_ms", "lag_ms"], source=dict(x.source, name=BLOCK_NAME),
                                 history=history)
    return attach_plot(out, plot)
