"""Sorted units stored in recording files (NWB units table, Blackrock .nev, Spike2 WaveMark, TDT snips, Plexon,
Neuralynx …) as Clusters, the data block's second output "units".

Each unit: the channel (electrode) it belongs to (a number; a channel known by name only gets the next free
number and keeps its name in the metrics, "electrode"), the recorder's unit number, its spike times (s, the signal's
clock) and, when the file has them, one waveform per spike. Units are numbered within their channel (Clusters
label 0, 1 … in the order of the recorder's unit numbers); the recorder's number is kept in the metrics ("unit"),
with its name, and a recorder's noise unit (e.g. Blackrock 255) gets the curation label "noise". All spikes keep a
cluster (no -1): an unsorted recorder unit (often unit 0) is a unit like the others, so nothing disappears from
PSTH, rates or bursts.

Waveforms: a unit may have several wires (tetrodes); the wire where its mean waveform is largest is kept. When
the units' waveforms differ in rate or length, or there would be more than MAX_WAVEFORM_VALUES values, no
waveforms are kept (warning) and Clusters has spike times only. The Clusters' fs is the waveforms' rate (spike
times are to the nearest waveform sample), else the signal's.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from nims.api import ClusterData, warn

MAX_WAVEFORM_VALUES = 200_000_000   # 800 MB of float32
UNIT_TO_UV = {"v": 1e6, "volt": 1e6, "volts": 1e6, "mv": 1e3, "uv": 1.0, "µv": 1.0, "μv": 1.0, "nv": 1e-3}


@dataclass
class Unit:
    channel: object                      # channel / electrode id
    unit: int                            # the recorder's unit number
    times: np.ndarray                    # spike times (s)
    waveforms: np.ndarray | None = None  # (n_spikes, n_samples) µV, or (n_spikes, n_wires, n_samples)
    pre: int | None = None               # samples before the peak (None = from the mean waveform)
    wf_fs: float | None = None           # waveform sampling rate
    metrics: dict = field(default_factory=dict)


def uv_scale(units: str) -> float:
    return UNIT_TO_UV.get(str(units).strip().lower(), 1.0)


def _one_wire(w: np.ndarray) -> np.ndarray:
    if w.ndim == 3:  # (n, wires, samples): the wire with the largest mean waveform
        m = np.abs(w.mean(axis=0))
        w = w[:, int(np.argmax(m.max(axis=1))), :]
    return w


def clusters_from_units(units: list[Unit], fs: float | None, what: str, header=None, source=None,
                        bad_intervals=(), noise_units=(), t0: float = 0.0,
                        duration_s: float | None = None) -> ClusterData | None:
    """Clusters from the units (None when there are none). `fs`: the signal's rate (used without waveforms).
    `what`: the file kind for the clustering note ("Blackrock .nev", …). `noise_units`: recorder unit numbers
    that mean noise. `t0` / `duration_s`: the recording's start (s, on the units' clock) and length, so spike
    positions count from the recording's first sample and rates use its length (like spikes detected on it)."""
    early = 0
    for u in units:
        times = np.asarray(u.times, np.float64)
        keep = times >= t0
        if not keep.all():
            early += int((~keep).sum())
            u.times = times[keep]
            if u.waveforms is not None:
                u.waveforms = np.asarray(u.waveforms)[keep]
    if early:
        warn(f"{what}: {early} spike(s) before the recording starts ({t0:g} s) were left out")
    units = [u for u in units if len(u.times)]
    if not units:
        return None
    ints = [int(u.channel) for u in units if isinstance(u.channel, (int, np.integer))]
    text_ids: dict = {}
    for u in units:  # a channel known by name only gets the next free number (the name stays in the metrics)
        if not isinstance(u.channel, (int, np.integer)):
            name = str(u.channel)
            u.metrics.setdefault("electrode", name)
            u.channel = text_ids.setdefault(name, max(ints + list(text_ids.values()), default=0) + 1)
        else:
            u.channel = int(u.channel)
    shapes = {(u.wf_fs, None if u.waveforms is None else _one_wire(np.asarray(u.waveforms)).shape[1])
              for u in units}
    with_wf = all(u.waveforms is not None and u.wf_fs for u in units) and len(shapes) == 1
    n_values = sum(len(u.times) for u in units) * (next(iter(shapes))[1] or 0) if with_wf else 0
    if with_wf and n_values > MAX_WAVEFORM_VALUES:
        warn(f"{what}: {n_values / 1e6:.0f} M waveform values are too many to keep; the units have spike times only")
        with_wf = False
    elif not with_wf and any(u.waveforms is not None for u in units):
        warn(f"{what}: the units' waveforms differ in rate or length; the units have spike times only")
    rate = float(next(iter(shapes))[0]) if with_wf else float(fs or 30000.0)
    per_channel: dict = {}
    for u in sorted(units, key=lambda u: (u.channel, u.unit)):
        per_channel.setdefault(u.channel, []).append(u)
    spike_channel, peak, labels, waves, metrics = [], [], [], [], []
    pre = 0
    if with_wf:
        mean = np.concatenate([_one_wire(np.asarray(u.waveforms, np.float32)) for u in units]).mean(axis=0)
        given = {u.pre for u in units if u.pre is not None and u.pre >= 0}
        pre = given.pop() if len(given) == 1 else int(np.argmax(np.abs(mean)))
    for ch, group in per_channel.items():
        for k, u in enumerate(group):
            n = len(u.times)
            spike_channel += [ch] * n
            peak.append(np.round((np.asarray(u.times, np.float64) - t0) * rate).astype(np.int64))
            labels.append(np.full(n, k, np.int64))
            if with_wf:
                waves.append(_one_wire(np.asarray(u.waveforms, np.float32)))
            m = {"channel": ch, "label": k, "n": int(n), "unit": int(u.unit), **u.metrics}
            if u.unit in noise_units:
                m["group"] = "noise"
            metrics.append(m)
    peak_index = np.concatenate(peak)
    order = np.argsort(peak_index, kind="stable")
    n_samp = waves[0].shape[1] if with_wf else 0
    wf = np.concatenate(waves)[order] if with_wf else np.zeros((len(peak_index), 0), np.float32)
    channels = list(per_channel)
    return ClusterData(fs=rate, t0=float(t0), detection={"duration_s": float(duration_s)} if duration_s else {},
                       channels=channels, header=dict(header or {}), source=dict(source or {}),
                       waveforms=wf, spike_channel=np.asarray(spike_channel, np.int64)[order],
                       peak_index=peak_index[order], labels=np.concatenate(labels)[order],
                       features=np.zeros((len(peak_index), 0)), pre=pre if with_wf else 0,
                       post=(n_samp - pre) if with_wf else 0, metrics=metrics,
                       clustering={"algorithm": f"sorted in the recorder ({what})"},
                       bad_intervals=[list(iv) for iv in bad_intervals])


# --- neo -----------------------------------------------------------------------------------------------
def _parse_id(name: str, ident: str) -> tuple[list[str], object, int | None]:
    """(group tokens, channel, unit) from neo's spike channel id / name: "ch3#255", "ch5#0", "chTT1#40#0"."""
    text = ident if "#" in ident else name
    tokens = [t.strip() for t in text.split("#")]
    unit = int(tokens[-1]) if len(tokens) > 1 and tokens[-1].isdigit() else None
    head = tokens[-2] if len(tokens) > 1 else tokens[0]
    m = re.fullmatch(r"(?:ch)?(\d+)", head)
    channel = int(m.group(1)) if m else head
    return tokens[:-2], channel, unit


def _spike_channels(r):
    try:
        return r.header["spike_channels"]
    except Exception:
        return []


def neo_units(r, what: str, fs: float | None, segments=(0,), noise_units=(), header=None, source=None,
              waveforms: bool = True, t0: float = 0.0, duration_s: float | None = None) -> ClusterData | None:
    """The sorted units of a neo rawio (block 0, `segments`) as Clusters, or None. The same spikes listed once per
    wire of a tetrode (Neuralynx) are kept once. Never raises: an unreadable unit is skipped."""
    sc = _spike_channels(r)
    units, seen = [], set()
    for i in range(len(sc)):
        name, ident = str(sc[i]["name"]), str(sc[i]["id"])
        group, channel, unit = _parse_id(name, ident)
        try:
            ts = [r.get_spike_timestamps(block_index=0, seg_index=s, spike_channel_index=i, t_start=None, t_stop=None)
                  for s in segments]
            t = np.concatenate([np.asarray(r.rescale_spike_timestamp(x, dtype="float64"))
                                for x in ts]) if ts else np.zeros(0)
        except Exception:
            continue
        if not len(t):
            continue
        key = (tuple(group), unit, len(t), t.tobytes()) if group else None
        if key is not None and key in seen:  # a tetrode's other wire: the same spikes again
            continue
        if key is not None:
            seen.add(key)
        wf = None
        if waveforms:
            try:
                raw = [r.get_spike_raw_waveforms(block_index=0, seg_index=s, spike_channel_index=i, t_start=None,
                                                 t_stop=None) for s in segments]
                raw = [w for w in raw if w is not None and len(w)]
                if raw:
                    wf = np.concatenate([np.asarray(r.rescale_waveforms_to_float(w, dtype="float32",
                                                                                 spike_channel_index=i))
                                         for w in raw]) * np.float32(uv_scale(sc[i]["wf_units"]))
                    if len(wf) != len(t):
                        wf = None
            except Exception:
                wf = None
        units.append(Unit(channel=channel, unit=unit if unit is not None else i, times=t, waveforms=wf,
                          pre=int(sc[i]["wf_left_sweep"]), wf_fs=float(sc[i]["wf_sampling_rate"] or 0) or None,
                          metrics={"name": name.strip() or ident}))
    return clusters_from_units(units, fs, what, header=header, source=source, noise_units=noise_units, t0=t0,
                               duration_s=duration_s)


def neo_unit_count(r, segments=(0,)) -> int:
    """How many spikes the sorted units hold (tetrode wires counted once). Reads spike times, not waveforms."""
    c = neo_units(r, "", None, segments=segments, waveforms=False)
    return 0 if c is None else c.n_spikes


# --- the data block's ports ----------------------------------------------------------------------------
UNITS_PORT = "units"


def with_units(value, clusters):
    """A reader's result with the units as a second output: {"out": signal, "units": clusters} (or the rate ports of
    a multi-rate file plus "units"). Unchanged when there are no units."""
    if clusters is None:
        return value
    ports = dict(value) if isinstance(value, dict) else {"out": value}
    ports[UNITS_PORT] = clusters
    return ports


def probe_with_units(info: dict, n_spikes: int) -> dict:
    """A probe result that also announces the "units" output (so the port exists before the file is loaded)."""
    if not n_spikes:
        return info
    outs = dict(info.get("outputs") or {"out": {"kind": info.get("kind", "signal")}})
    outs[UNITS_PORT] = {"kind": ClusterData.kind, "spikes": int(n_spikes)}
    summary = dict(info.get("summary") or {}, units=f"{int(n_spikes)} spikes")
    return dict(info, outputs=outs, summary=summary)
