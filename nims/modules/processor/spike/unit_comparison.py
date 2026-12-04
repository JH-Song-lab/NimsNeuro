"""Block: Unit comparison — how alike the mean waveforms of units are, within one recording or between recordings
(nims/modlib/internal/spike/unit_similarity.py).

Inputs: spikes1, spikes2, … (Spikes or Clusters; a new input appears when one is connected). With one input its
units are compared with each other (two clusters that are one neuron split in two); with several, the units of
different inputs too (the same neuron found again in another session). Units are named as in PSTH ("5" = channel,
"5/1" = channel / cluster), with the input in front when there are several ("in2 5/1").

  * Pairs: units on the same channel only, or on any channel. "Between inputs only" leaves out pairs from the
    same input (shown when a second input is connected).
  * Shift up to: the templates may be shifted against each other by up to this much (detection points differ a
    little between recordings); the best-matching shift counts.
  * Recordings with another sampling rate or snippet length: their templates are put on the first input's time
    grid (0 = detection point) and only the common part is compared.

Double-click the block: its settings next to the matrix of correlations between every two units (click a cell),
and the two templates of the chosen pair drawn on top of each other.

Output: table, one row per pair: unit_a, unit_b (, input_a, input_b), channel_a, channel_b (, cluster_a / b,
label_a / b), correlation, lag_ms, rms_diff_uv, p2p_ratio, rate_a_hz, rate_b_hz, and with several inputs
best_match: the two units are each other's most similar unit in the other's input.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from nims.api import ClusterData, SpikeData, TableData, attach_plot, param, processor, to_dict, warn
from nims.modlib.internal.spike.curation import duration_s
from nims.modlib.internal.spike.train_units import UNIT_MODES
from nims.modlib.internal.spike.unit_similarity import compare_templates
from nims.modlib.internal.spike.units import make_units

BLOCK_NAME = "Unit comparison"
SAME_CHANNEL, ANY_CHANNEL = "Same channel only", "Any channel"
MAX_UNITS = 400


@dataclass
class UnitComparisonParams:
    pairs: str = param(SAME_CHANNEL, label="Pairs", choices=[SAME_CHANNEL, ANY_CHANNEL],
                       help="Compare units on the same channel only, or every two units")
    between_only: bool = param(True, label="Between inputs only",
                               help="Leave out pairs of units from the same input",
                               show=lambda p, ports: "spikes2" in ports)
    max_shift_ms: float = param(0.2, label="Shift up to (ms)", min=0.0, decimals=3,
                                help="The templates may be shifted against each other by up to this much")
    unit_mode: str = param("per cluster", label="Clusters", choices=UNIT_MODES,
                           help="Clusters input: one unit per cluster, or pool the clusters of each channel")


@dataclass
class UnitComparisonView:
    """What the window draws (attached to the output table)."""
    units: list                                    # names
    labels: list                                   # curation labels ("" when none)
    t_ms: np.ndarray                               # common time grid
    templates: np.ndarray                          # (n_units, n_samples), NaN outside a template's own snippet
    corr: np.ndarray                               # (n_units, n_units), NaN for pairs not compared
    pairs: list = field(default_factory=list)      # [(i, j, correlation, lag in samples)] most similar first


@processor(BLOCK_NAME, inputs={"spikes*": SpikeData}, outputs={"table": TableData}, params=UnitComparisonParams,
           window=BLOCK_NAME)
def unit_comparison(p: UnitComparisonParams, **inputs) -> TableData:
    """Similarity of the units' mean waveforms (correlation, difference, size ratio), within or between inputs."""
    xs = [x for x in inputs.get("spikes") or [] if x is not None]
    if any(isinstance(x, SpikeData) and not x.has_waveforms for x in xs):
        raise ValueError(f"{BLOCK_NAME}: some spikes have no waveforms (spike times only, e.g. units read from a "
                         f"file) — units are compared by their average waveforms.")
    if not xs or not all(isinstance(x, SpikeData) for x in xs):
        raise ValueError(f"{BLOCK_NAME}: connect spikes or clusters (Spike Detection / Clustering / Curation).")
    multi = len(xs) > 1
    base = xs[0]
    grid = base.waveform_time() * 1000.0
    units = []                                      # (input no., name, channel, cluster, label, template, rate)
    for n, x in enumerate(xs, start=1):
        if x.n_spikes == 0:
            warn(f"{BLOCK_NAME}: spikes{n} has no spikes")
            continue
        labelled = isinstance(x, ClusterData) and p.unit_mode == "per cluster" and len(x.labels) == x.n_spikes
        t = x.waveform_time() * 1000.0
        dur = duration_s(x)
        for name, ch, k, m in make_units(x, p.unit_mode):
            if not m.any():
                continue
            tpl = np.asarray(x.waveforms[m], np.float64).mean(axis=0)
            if len(t) != len(grid) or not np.allclose(t, grid):
                tpl = np.interp(grid, t, tpl, left=np.nan, right=np.nan)
            label = x.group_of(ch, k) if labelled and k >= 0 else ""
            units.append((n, f"in{n} {name}" if multi else name, ch, int(k), label, tpl,
                          int(m.sum()) / dur if dur > 0 else float("nan")))
    if len(units) < 2:
        raise ValueError(f"{BLOCK_NAME}: there are fewer than two units to compare.")
    if len(units) > MAX_UNITS:
        raise ValueError(f"{BLOCK_NAME}: {len(units)} units — compare at most {MAX_UNITS} (choose fewer inputs, or "
                         f"pool the clusters per channel).")
    if multi and any(float(x.fs) != float(base.fs) for x in xs):
        warn(f"{BLOCK_NAME}: the inputs have different sampling rates — templates were put on spikes1's time grid")
    shift = int(round(p.max_shift_ms / 1000.0 * base.fs))
    dt_ms = 1000.0 / base.fs
    nu = len(units)
    corr = np.full((nu, nu), np.nan)
    np.fill_diagonal(corr, 1.0)
    found = []
    for i in range(nu):
        for j in range(i + 1, nu):
            a, b = units[i], units[j]
            if p.pairs == SAME_CHANNEL and a[2] != b[2]:
                continue
            if multi and p.between_only and a[0] == b[0]:
                continue
            res = compare_templates(a[5], b[5], shift)
            corr[i, j] = corr[j, i] = res["correlation"]
            found.append((i, j, res))
    if not found:
        raise ValueError(f"{BLOCK_NAME}: no pair of units to compare — "
                         + ("no channel has units in two inputs; choose 'Any channel'" if p.pairs == SAME_CHANNEL
                            else "connect a second input, or untick 'Between inputs only'"))
    # mutual best match between inputs: each unit's most similar unit in the other unit's input
    best = {}
    for i, j, res in found:
        r = res["correlation"]
        if not np.isfinite(r):
            continue
        for u, v in ((i, j), (j, i)):
            key = (u, units[v][0])
            if key not in best or r > best[key][1]:
                best[key] = (v, r)
    labelled_any = any(u[4] for u in units) or any(isinstance(x, ClusterData) and p.unit_mode == "per cluster"
                                                   for x in xs)
    cols = {"unit_a": [], "unit_b": []}
    if multi:
        cols["input_a"], cols["input_b"] = [], []
    cols["channel_a"], cols["channel_b"] = [], []
    if labelled_any:
        cols.update(cluster_a=[], cluster_b=[], label_a=[], label_b=[])
    for k in ("correlation", "lag_ms", "rms_diff_uv", "p2p_ratio", "rate_a_hz", "rate_b_hz"):
        cols[k] = []
    if multi:
        cols["best_match"] = []
    for i, j, res in found:
        a, b = units[i], units[j]
        cols["unit_a"].append(a[1])
        cols["unit_b"].append(b[1])
        if multi:
            cols["input_a"].append(a[0])
            cols["input_b"].append(b[0])
        cols["channel_a"].append(a[2])
        cols["channel_b"].append(b[2])
        if labelled_any:
            cols["cluster_a"].append(a[3])
            cols["cluster_b"].append(b[3])
            cols["label_a"].append(a[4])
            cols["label_b"].append(b[4])
        cols["correlation"].append(round(res["correlation"], 4) if np.isfinite(res["correlation"]) else np.nan)
        cols["lag_ms"].append(round(res["lag"] * dt_ms, 4))
        cols["rms_diff_uv"].append(round(res["rms_diff"], 3) if np.isfinite(res["rms_diff"]) else np.nan)
        cols["p2p_ratio"].append(round(res["p2p_ratio"], 4) if np.isfinite(res["p2p_ratio"]) else np.nan)
        cols["rate_a_hz"].append(round(a[6], 4) if np.isfinite(a[6]) else np.nan)
        cols["rate_b_hz"].append(round(b[6], 4) if np.isfinite(b[6]) else np.nan)
        if multi:
            mutual = (a[0] != b[0] and best.get((i, b[0]), (None,))[0] == j and best.get((j, a[0]), (None,))[0] == i)
            cols["best_match"].append(bool(mutual))
    step = {"op": BLOCK_NAME, "inputs": len(xs), "units": nu, "pairs_compared": len(found), **to_dict(p)}
    table = TableData.from_columns(cols, ids=["unit_a", "unit_b"],
                                   info=["input_a", "input_b", "channel_a", "channel_b", "best_match"],
                                   source=dict(base.source, name=BLOCK_NAME),
                                   history=list(base.history) + [step])
    order = sorted(found, key=lambda f: -(f[2]["correlation"] if np.isfinite(f[2]["correlation"]) else -2))
    view = UnitComparisonView(units=[u[1] for u in units], labels=[u[4] for u in units], t_ms=grid,
                              templates=np.array([u[5] for u in units], np.float32), corr=corr,
                              pairs=[(i, j, r["correlation"], r["lag"]) for i, j, r in order])
    return attach_plot(table, view)
