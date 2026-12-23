"""Block: Measure — amplitudes and latencies in a time window (like the cursors of Spike2 / Brainstorm).

Connect epochs (Epochs block) or a continuous signal (e.g. an Epoch average) and open the block
(double-click or "Edit…"): drag the two cursors over the average waveform of a channel to set the
window, tick the measurements and watch the numbers update.

Window: `start` – `end` in seconds from the event onset (epochs) or from the start of the data (signal).
Measurements (per channel, inside the window)
  * peak:         the largest value ("max"), the most negative ("min") or the largest in size ("abs",
                  sign kept), in the data's units (µV)
  * peak latency: time of that peak (same time axis as the window)
  * mean:         average value
  * area:         integral over the window (trapezoids), units × s
  * RMS:          root mean square

Rows: "each epoch" gives one row per channel × epoch (with its event label); "label average" first
averages the epochs of each label and measures that waveform (one row per channel × label, the usual
way to measure ERP peaks). A signal input gives one row per channel. Bad channels are skipped when
"Skip bad channels" is on. The output is a table (Table view, Save as CSV / Excel).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nims.api import signal_bytes
from nims.api import EpochedData, SignalData, TableData, param, processor, to_dict, warn

BLOCK_NAME = "Measure"
POLARITIES = ["max", "min", "abs"]
ROWS = ["each epoch", "label average"]
# (param name, table column, short name on the block face)
MEASURES = [("m_peak", "peak", "peak"), ("m_latency", "peak_latency_s", "latency"), ("m_mean", "mean", "mean"),
            ("m_area", "area", "area"), ("m_rms", "rms", "RMS")]


@dataclass
class MeasureParams:
    start: float = param(0.0, label="Start (s)", decimals=4, hidden=True,
                         help="Window start: s from the onset (epochs) or from the data start (signal)")
    end: float = param(0.1, label="End (s)", decimals=4, hidden=True, help="Window end (same time axis)")
    polarity: str = param("max", label="Peak", choices=POLARITIES, hidden=True,
                          help="max = most positive, min = most negative, abs = largest in size")
    m_peak: bool = param(True, label="Peak amplitude", hidden=True)
    m_latency: bool = param(True, label="Peak latency", hidden=True)
    m_mean: bool = param(True, label="Mean", hidden=True)
    m_area: bool = param(False, label="Area", hidden=True)
    m_rms: bool = param(False, label="RMS", hidden=True)
    rows: str = param("each epoch", label="Rows", choices=ROWS, hidden=True,
                      help="each epoch, or measure the average waveform of each label")
    skip_bad: bool = param(True, label="Skip bad channels", hidden=True)


def chosen(p: MeasureParams) -> list[tuple[str, str, str]]:
    return [m for m in MEASURES if getattr(p, m[0])]


def fmt_s(t: float) -> str:
    s = f"{t:.4f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def describe(p: MeasureParams) -> list[tuple[str, str]]:
    names = [m[2] if m[0] != "m_peak" else f"peak ({p.polarity})" for m in chosen(p)]
    return [("Window", f"{fmt_s(float(p.start))} – {fmt_s(float(p.end))} s"),
            ("Measure", ", ".join(names) or "nothing (tick some)"), ("Rows", str(p.rows))]


def window_index(t: np.ndarray, start: float, end: float, where: str = "") -> np.ndarray:
    """Sample indices with start <= t <= end. Raises ValueError when the window misses the data."""
    if end <= start:
        raise ValueError(f"Measure: the window end ({end:g} s) must be after its start ({start:g} s).")
    if not len(t):
        raise ValueError("Measure: the input has no samples.")
    idx = np.flatnonzero((t >= start - 1e-12) & (t <= end + 1e-12))
    if not len(idx):
        raise ValueError(f"Measure: the window {start:g} – {end:g} s is outside the data{where} "
                         f"({t[0]:g} – {t[-1]:g} s).")
    if start < t[0] - 1e-9 or end > t[-1] + 1e-9:
        warn(f"Measure: the window {start:g} – {end:g} s was clipped to the data ({t[0]:g} – {t[-1]:g} s)")
    return idx


def measure_waves(t: np.ndarray, y: np.ndarray, p: MeasureParams) -> dict[str, np.ndarray]:
    """Measurements of waves y (n_waves, n_samples) inside the window: {column: values (n_waves,)}."""
    y = np.atleast_2d(np.asarray(y, dtype=np.float64))
    idx = window_index(t, float(p.start), float(p.end))
    tw, yw = t[idx], y[:, idx]
    out = {}
    holed = ~np.isfinite(yw).all(axis=1) if yw.size else np.zeros(len(yw), bool)   # NaN / inf in the window
    if holed.any():
        warn("Measure: some waves have samples that are not numbers (NaN / inf) in the window — their values are "
             "left empty")
    if p.m_peak or p.m_latency:
        key = yw if p.polarity == "max" else (-yw if p.polarity == "min" else np.abs(yw))
        k = np.argmax(key, axis=1)
        if p.m_peak:
            out["peak"] = np.where(holed, np.nan, yw[np.arange(len(yw)), k])
        if p.m_latency:
            out["peak_latency_s"] = np.where(holed, np.nan, tw[k])   # argmax would point at the first NaN
    if p.m_mean:
        out["mean"] = yw.mean(axis=1)
    if p.m_area:
        out["area"] = np.trapezoid(yw, tw, axis=1) if len(tw) > 1 else np.zeros(len(yw))
    if p.m_rms:
        out["rms"] = np.sqrt((yw ** 2).mean(axis=1))
    if holed.any():                                   # every value of such a wave empty (inf too, not only NaN)
        out = {k: np.where(holed, np.nan, v) for k, v in out.items()}
    return out


def measure_table(p: MeasureParams, x) -> TableData:
    if not chosen(p):
        raise ValueError("Measure: no measurement chosen. Open the block and tick at least one.")
    rows = [r for r in range(x.n_channels) if not (p.skip_bad and x.channels[r] in x.bad_channels)]
    if not rows:
        raise ValueError("Measure: every channel is marked bad (untick \"Skip bad channels\").")
    records = []
    if isinstance(x, EpochedData):
        t = x.epoch_time()
        if x.n_epochs == 0:
            raise ValueError("Measure: the input has no epochs.")
        labels = list(x.epoch_labels) if len(x.epoch_labels) == x.n_epochs else [""] * x.n_epochs
        if p.rows == "label average":
            groups = list(dict.fromkeys(labels))
            for g in groups:
                sel = [i for i, s in enumerate(labels) if s == g]
                avg = np.asarray(x.data[sel][:, rows, :], dtype=np.float64).mean(axis=0)
                vals = measure_waves(t, avg, p)
                for j, r in enumerate(rows):
                    records.append(dict(_chan(x, r), label=g, epochs=len(sel), **{k: v[j] for k, v in vals.items()}))
        else:
            onsets = np.asarray(x.epoch_onsets, dtype=np.float64)
            for r in rows:
                vals = measure_waves(t, np.asarray(x.data[:, r, :]), p)
                for e in range(x.n_epochs):
                    records.append(dict(_chan(x, r), epoch=e + 1, label=labels[e],
                                        onset_s=float(onsets[e]) if e < len(onsets) else np.nan,
                                        **{k: v[e] for k, v in vals.items()}))
    elif isinstance(x, SignalData):
        t = np.arange(x.n_samples) / x.fs if x.fs else np.zeros(0)
        vals = measure_waves(t, np.asarray(x.data[rows]), p)
        for j, r in enumerate(rows):
            records.append(dict(_chan(x, r), **{k: v[j] for k, v in vals.items()}))
    else:
        raise ValueError(f"Measure: cannot measure {getattr(x, 'label', type(x).__name__)} data.")
    step = {"op": BLOCK_NAME, **to_dict(p)}
    # one row per channel × epoch, channel × label, or channel (signal input)
    ids = ["channel"] + ([] if not isinstance(x, EpochedData) else ["label"] if p.rows == "label average"
                         else ["epoch"])
    return TableData.from_records(records, ids=ids, info=["name", "label", "onset_s", "epochs"],
                                  source=dict(x.source, name=BLOCK_NAME),
                                  history=list(x.history) + [step])


def _chan(x, r: int) -> dict:
    name = x.channel_names[r] if r < len(x.channel_names) else ""
    return {"channel": x.channels[r], "name": str(name or "")}


def pick_input(inputs: dict):
    e, s = inputs.get("epochs"), inputs.get("signal")
    if e is not None and s is not None:
        raise ValueError("Measure: connect either epochs or a signal, not both.")
    if e is None and s is None:
        raise ValueError("Measure: connect epochs (Epochs block) or a signal.")
    return e if e is not None else s


def memory(p: MeasureParams, inputs) -> int:
    """Bytes needed: the waves in float64 and their window."""
    x = inputs.get("epochs") if inputs.get("epochs") is not None else inputs.get("signal")
    if x is None:
        return 0
    n = x.data.shape[-1]
    window = min(n, max(0.0, (p.end - p.start)) * x.fs + 1) / max(1, n)   # part of the waves in the window
    return int((3.3 + 6.0 * window) * signal_bytes(x)) + 10 * n


@processor(BLOCK_NAME, inputs={"epochs?": EpochedData, "signal?": SignalData}, outputs={"out": TableData},
           params=MeasureParams, window=BLOCK_NAME, describe=describe, memory=memory)
def measure(p: MeasureParams, **inputs) -> TableData:
    """Peak amplitude / latency, mean, area and RMS in a time window, per channel and epoch (or label
    average). Open the block to drag the window over the waveform and choose the measurements."""
    return measure_table(p, pick_input(inputs))
