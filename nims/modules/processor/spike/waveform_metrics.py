"""Block: Waveform metrics — the shape of each unit's mean waveform as numbers (nims/modlib/internal/spike/waveform_metrics.py).

Input: spikes (Spikes, or Clusters for one row per sorted unit; units are named and chosen as in PSTH: "5" =
channel, "5/1" = channel / cluster, "per channel" pools the clusters of a channel).
For each unit the mean waveform (template) is interpolated 10× finer and measured: trough and peak (µV),
peak to peak, trough-to-peak time, half-width of the trough, |peak| / |trough|, repolarization slope (trough
back to 0) and recovery slope (after the peak). `Polarity`: Auto takes the largest deflection as the trough
(an inverted, positive-going spike is measured flipped and its values signed back), or force it.

Double-click the block: its settings next to the template of one unit with the measured points marked (trough,
peak, the half-width line), optionally with the ± SD band of its spikes.

Output: table, one row per unit: unit, channel (, cluster, unit_label), spikes, polarity, trough_uv, peak_uv,
p2p_uv, trough_to_peak_ms, half_width_ms, peak_trough_ratio, repolarization_slope, recovery_slope (µV/ms).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from nims.api import SpikeData, TableData, attach_plot, param, processor, to_dict, warn
from nims.modlib.internal.spike.train_units import UNIT_MODES, per_cluster, units_pick
from nims.modlib.internal.spike.units import make_units, select_units
from nims.modlib.internal.spike.waveform_metrics import AUTO, POLARITIES, template_metrics

BLOCK_NAME = "Waveform metrics"
METRICS = ("polarity", "trough_uv", "peak_uv", "p2p_uv", "trough_to_peak_ms", "half_width_ms", "peak_trough_ratio",
           "repolarization_slope", "recovery_slope")


@dataclass
class WaveformMetricsParams:
    units: str = param("", label="Units",
                       help="Only these units: channels (5) or channel / cluster (5/1); nothing chosen = all",
                       pick=units_pick())
    unit_mode: str = param("per cluster", label="Clusters", choices=UNIT_MODES,
                           help="Clusters input: one unit per cluster, or pool the clusters of each channel")
    polarity: str = param(AUTO, label="Polarity", choices=POLARITIES,
                          help="Auto: the largest deflection is the trough; or say which way the spikes go")


@dataclass
class WaveformMetricsView:
    """What the window draws (attached to the output table): one template per unit with its marks."""
    units: list
    labels: list
    t_ms: np.ndarray                               # snippet time axis, 0 at the detection point
    templates: np.ndarray                          # (n_units, n_samples) µV
    sds: np.ndarray                                # (n_units, n_samples) µV
    marks: list = field(default_factory=list)     # template_metrics()["marks"] per unit
    rows: list = field(default_factory=list)      # the table row of each unit (dict)


def _round(v, nd=4):
    return round(float(v), nd) if isinstance(v, (int, float)) and np.isfinite(v) else float("nan")


@processor(BLOCK_NAME, inputs={"spikes": SpikeData}, outputs={"table": TableData}, params=WaveformMetricsParams,
           window=BLOCK_NAME)
def waveform_metrics(p: WaveformMetricsParams, **inputs) -> TableData:
    """Shape of each unit's mean waveform: trough-to-peak time, half-width, peak / trough ratio, slopes."""
    x = inputs.get("spikes")
    if not isinstance(x, SpikeData):
        raise ValueError(f"{BLOCK_NAME}: connect spikes (Spike Detection) or clusters (Spike Clustering / Curation).")
    if x.n_spikes == 0:
        raise ValueError(f"{BLOCK_NAME}: the spike input has no spikes.")
    if not x.has_waveforms:
        raise ValueError(f"{BLOCK_NAME}: these spikes have no waveforms (spike times only, e.g. units read from a "
                         f"file) — the metrics are measured on each unit's average waveform.")
    try:
        units = select_units(make_units(x, p.unit_mode), p.units)
    except ValueError as e:
        raise ValueError(str(e).replace("PSTH:", f"{BLOCK_NAME}:", 1)) from None
    labelled = per_cluster(x, p.unit_mode)
    cols = {"unit": [], "channel": []}
    if labelled:
        cols["cluster"], cols["unit_label"] = [], []
    cols["spikes"] = []
    for k in METRICS:
        cols[k] = []
    templates, sds, marks, rows, names, labels = [], [], [], [], [], []
    unmeasured = []
    for name, ch, k, m in units:
        waves = np.asarray(x.waveforms[m], np.float64)
        if not len(waves):
            continue
        mean = waves.mean(axis=0)
        res = template_metrics(mean, x.fs, x.pre, p.polarity)
        label = x.group_of(ch, k) if labelled and k >= 0 else ""
        row = {"unit": name, "channel": ch, "spikes": int(len(waves))}
        if labelled:
            row.update(cluster=int(k), unit_label=label)
        for key in METRICS:
            row[key] = res[key] if key == "polarity" else _round(res[key])
        for key, v in row.items():
            cols[key].append(v)
        if not np.isfinite(row["trough_to_peak_ms"]) or not np.isfinite(row["half_width_ms"]):
            unmeasured.append(name)
        templates.append(mean)
        sds.append(waves.std(axis=0, ddof=1) if len(waves) > 1 else np.zeros_like(mean))
        marks.append(res["marks"])
        rows.append(row)
        names.append(name)
        labels.append(label)
    if not rows:
        raise ValueError(f"{BLOCK_NAME}: the chosen units have no spikes.")
    if unmeasured:
        warn(f"{BLOCK_NAME}: some values of {', '.join(unmeasured[:10])}{' …' if len(unmeasured) > 10 else ''} "
             f"could not be measured (the trough or the peak is at the edge of the snippet)")
    step = {"op": BLOCK_NAME, **to_dict(p), "units": len(rows)}
    table = TableData.from_columns(cols, ids=["unit"], info=["channel", "polarity"],
                                   source=dict(x.source, name=BLOCK_NAME), history=list(x.history) + [step])
    view = WaveformMetricsView(units=names, labels=labels, t_ms=x.waveform_time() * 1000.0,
                               templates=np.array(templates, np.float32), sds=np.array(sds, np.float32),
                               marks=marks, rows=rows)
    return attach_plot(table, view)
