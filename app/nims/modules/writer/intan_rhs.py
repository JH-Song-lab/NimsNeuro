"""Writer: Intan RHS (.rhs), the layout read by Intan's loaders (nims/modlib/external/importrhsutilities.py,
Intan's Python/MATLAB RHS readers) and by the NIMS Intan RHS reader.

Stored
  * amplifier data as uint16, 0.195 µV/bit with offset 32768: the round trip error is at most half a
    step (0.0975 µV). Values beyond -6390 / +6390 µV are clipped and NaN/inf written as 0 (warnings
    give the number of samples).
  * timestamps round(t0·fs) + sample index (int32, so |t0| + duration must stay below ~19.8 h at 30 kHz).
  * header: when the signal came from an RHS file (header["intan"]) its settings (filters, notch,
    stimulation, eval board mode), notes, reference channel, signal groups and channel records (names,
    order, streams, impedances, spike triggers) are reproduced, with the sample rate set to fs and
    channels removed in NIMS kept as disabled channels. If the channels were renamed, reordered or
    added, they are laid out like a new recording. Without a source header: default settings (DSP 1 Hz,
    0.1-7500 Hz band, no notch, 1 µA stimulation step) and ports "Port A", "Port B", ... of 32 channels
    (native names A-000, ...; the custom names are the NIMS channel names).
    The version is the source's (3.0 when older) so loaders do not apply the notch filter again.
  * events: "DIN<n>" (n = 1..16) and the source's digital input labels become rising edges on that
    board digital input (1-sample pulses); a "stim" event of one channel becomes a 1-step, 1-sample
    stimulation marker on that channel (point events without a kind only). Event times are rounded to the
    nearest sample.
  * NIMS metadata as "NIMS:{json}" in note 3 (Intan tools show it as a note): channel ids/names, exact
    t0, history, bad intervals/channels, the sample count and the events not stored as digital/stim
    samples (other labels, outside the data, closer than 2 samples or 1 ms to the previous one on the
    same line, with a duration or a kind) as [time, label] or [time, label, duration, kind, channel id]. Skipped with a warning when note 3 holds a user note or the text would exceed 100 000
    characters (the events are dropped first).
Not stored: DC amplifier, board ADC/DAC and digital-out data (those channels are written disabled),
compliance / charge-recovery / amp-settle flags, the stimulation waveform and amplitude.
The last data block is padded to 128 samples (amplifier: last value repeated; stim / digital: 0); the
NIMS reader drops the padding using the sample count of note 3, Intan tools show it.
"""
from __future__ import annotations

import copy
import json
import re
import struct

import numpy as np

from nims.api import EventData, SignalData, warn, writer
from nims.modlib.internal.io.intan_format import (AMP, AMP_UV, BLOCK, DIN, MAGIC, NIMS_PREFIX, SETTINGS,
                                                  STIM_LABEL, block_dtype, din_label, stim_merge_samples)
from nims.modlib.internal.io.writer_meta import EVENT_META, nims_meta

MAX_NOTE = 100_000
DEFAULTS = {  # header values when the signal does not come from an RHS file
    "version": [3, 0], "dsp_enabled": 1, "actual_dsp_cutoff_frequency": 1.0, "actual_lower_bandwidth": 0.1,
    "actual_lower_settle_bandwidth": 1000.0, "actual_upper_bandwidth": 7500.0, "desired_dsp_cutoff_frequency": 1.0,
    "desired_lower_bandwidth": 0.1, "desired_lower_settle_bandwidth": 1000.0, "desired_upper_bandwidth": 7500.0,
    "notch_filter_mode": 0, "desired_impedance_test_frequency": 1000.0, "actual_impedance_test_frequency": 1000.0,
    "amp_settle_mode": 0, "charge_recovery_mode": 0, "stim_step_size": 1e-6, "recovery_current_limit": 1e-8,
    "recovery_target_voltage": 0.0, "notes": ["", "", ""], "eval_board_mode": 0, "reference_channel": "n/a",
    "groups": [],
}
TRIGGER = [1, -70, 0, 0]  # RHX defaults for a channel's spike-scope trigger
DIN_GROUP = ("Digital In Ports", "DIGITAL-IN")


def _qstring(s: str) -> bytes:
    raw = str(s).encode("utf-16-le")
    return struct.pack("<I", len(raw)) + raw


def _source_header(obj: SignalData) -> dict | None:
    src = obj.header.get("intan") if isinstance(obj.header, dict) else None
    if not isinstance(src, dict):
        return None
    try:
        h = copy.deepcopy(src)
        for g in h["groups"]:
            g["channels"] = [list(r) for r in g["channels"]]
            if g["name"] is None or g["prefix"] is None or any(len(r) != 15 for r in g["channels"]):
                raise ValueError
        return h
    except (KeyError, TypeError, ValueError):
        warn("Intan RHS: the source Intan header is incomplete; wrote default settings.")
        return None


def _names(obj: SignalData) -> list[str]:
    return [str(obj.channel_names[i]) if i < len(obj.channel_names) and obj.channel_names[i] else ""
            for i in range(obj.n_channels)]


def _keep_source_layout(groups: list, names: list[str]) -> bool:
    """Enable the source amplifier channels named like the data rows (same order, some may be gone)."""
    recs = [r for g in groups for r in g["channels"] if r[4] == AMP and r[5]]
    match, p = [], 0
    for name in names:
        while p < len(recs) and (not name or name not in (recs[p][0], recs[p][1])):
            p += 1
        if p == len(recs):
            return False
        match.append(p)
        p += 1
    keep = set(match)
    for i, r in enumerate(recs):
        r[5] = int(i in keep)
    for name, i in zip(names, match):
        recs[i][1] = name  # the reader names a channel by its custom name
    return True


def _port_groups(names: list[str]) -> list:
    groups = []
    for port, start in enumerate(range(0, len(names), 32)):
        letter = chr(ord("A") + port) if port < 26 else f"P{port}"
        chans = []
        for j, name in enumerate(names[start:start + 32]):
            native = f"{letter}-{j:03d}"
            stream = 2 * port + j // 16
            chans.append([native, name or native, j, j, AMP, 1, j % 16, stream, stream, *TRIGGER, 0.0, 0.0])
        groups.append({"name": f"Port {letter}", "prefix": letter, "enabled": 1, "n_channels": len(chans),
                       "n_amp": len(chans), "channels": chans})
    return groups


def _din_records(groups: list, labels: set) -> dict:
    """label -> digital input record that the reader labels that way. Labels "DIN<n>" without a record
    get a new one (not yet in a group: _add_din inserts the ones that end up carrying events)."""
    recs = [r for g in groups for r in g["channels"] if r[4] == DIN]
    out = {din_label(r): r for r in recs}
    used = {int(r[2]) for r in recs}
    for label in sorted(labels):
        m = re.fullmatch(r"DIN(\d+)", label)
        if label in out or not m or not 1 <= int(m.group(1)) <= 16 or int(m.group(1)) - 1 in used:
            continue
        n = int(m.group(1))
        native = f"DIGITAL-IN-{n:02d}"
        out[label] = [native, native, n - 1, n - 1, DIN, 1, 0, 0, 0, *TRIGGER[:1], 0, 0, 0, 0.0, 0.0]
        used.add(n - 1)
    return out


def _add_din(groups: list, records: list):
    if not records:
        return
    group = next((g for g in groups if any(r[4] == DIN for r in g["channels"])), None)         or next((g for g in groups if g["prefix"] == DIN_GROUP[1]), None)
    if group is None:
        group = {"name": DIN_GROUP[0], "prefix": DIN_GROUP[1], "enabled": 1, "n_channels": 0, "n_amp": 0,
                 "channels": []}
        groups.append(group)
    group["channels"] += sorted(records, key=lambda r: r[2])


def _plan_events(obj: SignalData, din_recs: dict, fs: float, n: int):
    """Split the events into digital edges {bit: samples}, stim markers {row: samples} and the rest."""
    ev = obj.events
    times, labels, channels, kinds, durations = ev.times, ev.labels, ev.event_channels, ev.kinds, ev.durations
    rows = {c: i for i, c in enumerate(obj.channels)}
    gap = stim_merge_samples(fs)
    din, stim, rest, bad = {}, {}, [], 0
    for i in np.argsort(times, kind="stable"):
        t, label = float(times[i]), labels[i]
        if not np.isfinite(t):
            bad += 1
            continue
        k = int(round((t - obj.t0) * fs))
        on, d, kind = channels[i], float(durations[i]), kinds[i]
        plain = d == 0 and not kind  # a sample on a line holds only a time (and a line / channel)
        if 0 <= k < n and plain and label in din_recs and on is None:
            ks = din.setdefault(int(din_recs[label][2]), [])
            if not ks or k - ks[-1] >= 2:
                ks.append(k)
                continue
        elif 0 <= k < n and plain and label == STIM_LABEL and on in rows:
            ks = stim.setdefault(rows[on], [])
            if not ks or k - ks[-1] > gap:
                ks.append(k)
                continue
        rest.append([t, label] if plain and on is None else [t, label, d, kind, on])
    if bad:
        warn(f"Intan RHS: {bad} events with a NaN/inf time were not stored.")
    return din, stim, rest


def _meta_note(obj: SignalData, user_note: str, n: int, events: list) -> str:
    if user_note:
        lost = f" and {len(events)} events" if events else ""
        warn(f"Intan RHS: note 3 holds a user note, so the NIMS metadata (channel ids, history, marks{lost}) "
             f"is not stored.")
        return user_note
    base = obj.derive(obj.data[:, :0], header={}, events=EventData())
    meta = nims_meta(base, drop=("header",) + EVENT_META)
    meta.update(n_samples=n, events=events)
    text = NIMS_PREFIX + json.dumps(meta)
    if len(text) > MAX_NOTE and events:
        warn(f"Intan RHS: {len(events)} events are too many for the note and were not stored.")
        meta["events"] = []
        text = NIMS_PREFIX + json.dumps(meta)
    if len(text) > MAX_NOTE:
        warn("Intan RHS: the NIMS metadata (history, marks) is too long for the note and was not stored.")
        return ""
    return text


def _header_bytes(h: dict, fs: float) -> bytes:
    version = [int(v) for v in h["version"]] if h["version"][0] >= 3 else [3, 0]
    out = [struct.pack("<Ihhf", MAGIC, *version, fs),
           struct.pack("<hffffffff", int(h[SETTINGS[0]]), *(h[k] for k in SETTINGS[1:])),
           struct.pack("<hff", int(h["notch_filter_mode"]), h["desired_impedance_test_frequency"],
                       h["actual_impedance_test_frequency"]),
           struct.pack("<hhfff", int(h["amp_settle_mode"]), int(h["charge_recovery_mode"]), h["stim_step_size"],
                       h["recovery_current_limit"], h["recovery_target_voltage"]),
           *(_qstring(s) for s in h["notes"]),
           struct.pack("<hh", 0, int(h["eval_board_mode"])), _qstring(h["reference_channel"]),
           struct.pack("<h", len(h["groups"]))]
    for g in h["groups"]:
        out += [_qstring(g["name"]), _qstring(g["prefix"])]
        recs = g["channels"]
        if recs:
            out.append(struct.pack("<hhh", 1, len(recs), sum(r[4] == AMP for r in recs)))
            for r in recs:
                out += [_qstring(r[0]), _qstring(r[1]),
                        struct.pack("<hhhhhHhhhhhff", *map(int, r[2:13]), *map(float, r[13:15]))]
        elif g.get("enabled", 0) == 0:  # a disabled group declares channels but has no records
            out.append(struct.pack("<hhh", 0, g.get("n_channels", 0), g.get("n_amp", 0)))
        else:
            out.append(struct.pack("<hhh", 1, 0, 0))
    return b"".join(out)


@writer("Intan RHS", extension="rhs", data_types=(SignalData,),
        description="Intan stimulation/recording (.rhs, 16 bit, 0.195 µV/bit)")
def write_rhs(obj: SignalData, path: str):
    data = np.asarray(obj.data)
    n_ch, n = data.shape
    if n_ch == 0 or n == 0:
        raise ValueError("Intan RHS: the signal is empty.")
    fs = float(obj.fs)
    if abs(np.float32(fs) - fs) > 1e-6 * fs:
        warn(f"Intan RHS: the sample rate {fs:g} Hz is stored as a 32-bit float ({float(np.float32(fs)):g} Hz).")
    n_blocks = -(-n // BLOCK)
    ts0 = int(round(obj.t0 * fs))
    if ts0 < -2 ** 31 or ts0 + n_blocks * BLOCK > 2 ** 31:
        raise ValueError(f"Intan RHS: t0 = {obj.t0:g} s and the duration do not fit the 32-bit sample "
                         f"timestamps at {fs:g} Hz. Shift t0 or save another format (NWB).")

    src = _source_header(obj)
    h = dict(DEFAULTS, **(src or {}))
    names = _names(obj)
    if not (src and _keep_source_layout(h["groups"], names)):
        h["groups"] = _port_groups(names) + [g for g in h["groups"]  # keep the analog / digital groups
                                             if g["channels"] and not any(r[4] == AMP for r in g["channels"])]
    for g in h["groups"]:  # no data for these: DC is not saved, analog / digital out are disabled
        for r in g["channels"]:
            if r[4] not in (AMP, DIN):
                r[5] = 0
    din_recs = _din_records(h["groups"], set(obj.events.label_names))
    din_ev, stim_ev, rest = _plan_events(obj, din_recs, fs, n)
    present = {id(r) for g in h["groups"] for r in g["channels"]}
    used = [r for r in din_recs.values() if int(r[2]) in din_ev]
    for r in used:
        r[5] = 1
    _add_din(h["groups"], [r for r in used if id(r) not in present])
    h["notes"] = list(h["notes"])
    h["notes"][2] = _meta_note(obj, h["notes"][2], n, rest)
    h["dc_amplifier_data_saved"] = 0
    dt = block_dtype(h)

    din_raw = np.zeros(n_blocks * BLOCK, np.uint16)
    for bit, ks in din_ev.items():
        din_raw[ks] |= np.uint16(1 << bit)
    stim_rows = np.array([r for r, ks in stim_ev.items() for _ in ks], dtype=np.int64)
    stim_k = np.array([k for ks in stim_ev.values() for k in ks], dtype=np.int64)

    clipped = nonfinite = 0
    per = max(1, (8 << 20) // dt.itemsize)
    with open(path, "wb") as fh:
        fh.write(_header_bytes(h, fs))
        for b0 in range(0, n_blocks, per):
            nb = min(per, n_blocks - b0)
            a, size = b0 * BLOCK, nb * BLOCK
            blk = np.zeros(nb, dt)
            blk["t"] = (ts0 + a + np.arange(size)).reshape(nb, BLOCK)
            q = np.rint(np.asarray(data[:, a:a + size], np.float64) / AMP_UV) + 32768
            bad = ~np.isfinite(q)
            if bad.any():
                nonfinite += int(bad.sum())
                q[bad] = 32768
            out = (q < 0) | (q > 65535)
            clipped += int(out.sum())
            q = np.clip(q, 0, 65535)
            if q.shape[1] < size:  # last block: repeat the last sample
                q = np.pad(q, ((0, 0), (0, size - q.shape[1])), mode="edge")
            blk["amp"] = q.astype(np.uint16).reshape(n_ch, nb, BLOCK).transpose(1, 0, 2)
            sel = (stim_k >= a) & (stim_k < a + size)
            s = stim_k[sel] - a
            blk["stim"][s // BLOCK, stim_rows[sel], s % BLOCK] = 1
            if "din" in dt.names:
                blk["din"] = din_raw[a:a + size].reshape(nb, BLOCK)
            fh.write(blk.tobytes())
    if clipped:
        warn(f"Intan RHS: {clipped} samples beyond ±{32768 * AMP_UV:.0f} µV were clipped to the 16-bit range.")
    if nonfinite:
        warn(f"Intan RHS: {nonfinite} NaN/inf samples were written as 0 µV.")
