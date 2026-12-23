"""Reader: Intan RHS (.rhs), Intan's stimulation / recording controller format.

The header is parsed here with the layout of the vendored Intan loader
(nims/modlib/external/importrhsutilities.py, the reference) and the 128-sample data blocks are read with
numpy in chunks: amplifier data in float32 µV (0.195 µV/bit). Files from RHX < 3.0 recorded with a
notch filter get the same notch the Intan loader applies (RHX >= 3.0 saves it already filtered).

Events (SignalData.events, absolute seconds on the SignalData.time() clock):
  * board digital inputs: one event per rising edge (a line already high at the first sample counts),
    label "DIN<n>" (n = native channel number 1..16, i.e. DIGITAL-IN-0n), or the custom channel
    name when the channel was renamed in RHX;
  * stimulation: one event per pulse onset on each amplifier channel (non-zero current; phases or
    samples less than 1 ms apart are one pulse), label "stim", channel = that channel's id (1..n).
More outputs of the data block (samples left in the file, read in parts when a block uses them), in µV like the
amplifier data: "DC" (DC amplifier data, -19.23 mV/bit around 512, when saved), "ADC" (board analog inputs,
312.5 µV/bit around 32768) and "DAC" (board analog outputs, same scale). They carry the common events (digital
inputs), not the stimulation events of amplifier channels.
Not loaded: digital-out data, compliance / charge-recovery / amp-settle flags. Each channel's electrode impedance (magnitude in ohms and phase in degrees, measured at the
header's impedance test frequency) goes to SignalData.electrodes.

header["intan"] keeps the raw header (settings, notes, every signal group and channel record, see
CHANNEL_FIELDS) so the Intan RHS writer can reproduce it. Files written by NIMS carry "NIMS:{json}"
in note 3; it restores channel ids/names, exact t0, history, bad intervals/channels, events that are
not digital/stim edges and the sample count (the writer pads the last block).

The probe reads the header, the file size and the first timestamp only (no samples, so no events).
"""
from __future__ import annotations

import os
import struct

import numpy as np

from nims.api import EventData, FileArray, SignalData, reader, warn
from nims.modlib.internal.io.intan_format import (ADC, AMP, AMP_UV, DAC, BLOCK, CHANNEL_FIELDS, DIN, NIMS_PREFIX, NOTCH_HZ, SETTINGS,
                                                  block_dtype, din_label, enabled_channels, read_intan_header,
                                                  STIM_LABEL, stim_merge_samples)
from nims.modlib.internal.io.reader_common import electrodes_from, source_info
from nims.modlib.internal.io.recording_info import from_intan, share_recording
from nims.modlib.internal.io.reader_probe import parse_meta, signal_probe


def _layout(path: str):
    with open(path, "rb") as fid:
        h = read_intan_header(fid)
    dt = block_dtype(h)
    rest = os.path.getsize(path) - h["header_bytes"]
    if rest % dt.itemsize:
        raise ValueError(f"RHS: the data is not a whole number of 128-sample blocks ({rest % dt.itemsize} "
                         f"extra bytes): truncated file?")
    return h, dt, rest // dt.itemsize


def _nims_note(h: dict) -> dict:
    """Pops the NIMS metadata from note 3 (header["intan"]["notes"] then holds the user notes only)."""
    if h["notes"][2].startswith(NIMS_PREFIX):
        meta = parse_meta(h["notes"][2][len(NIMS_PREFIX):])
        h["notes"][2] = ""
        return meta
    return {}


def _resolve(meta: dict, amp: list, first_ts: int | None, fs: float, n_file: int):
    """(ids, names, t0, n_samples) from the file, refined by the NIMS note when it matches."""
    ids, names = list(range(1, len(amp) + 1)), [r[1] or r[0] for r in amp]
    if len(meta.get("channels") or []) == len(amp):
        ids = list(meta["channels"])
        if len(meta.get("channel_names") or []) == len(amp):
            names = list(meta["channel_names"])
    t0 = first_ts / fs if first_ts is not None else 0.0
    if isinstance(meta.get("t0"), (int, float)) and abs(meta["t0"] - t0) < 1 / fs:
        t0 = float(meta["t0"])
    n = meta.get("n_samples")
    n = int(n) if isinstance(n, int) and n_file - BLOCK < n <= n_file else n_file
    return ids, names, t0, n


def _public_header(h: dict, n_blocks: int) -> dict:
    """Readable summary (vendor loader key names) + the raw header under "intan"."""
    fs = h["sample_rate"]
    freq = {"amplifier_sample_rate": fs, "board_adc_sample_rate": fs, "board_dig_in_sample_rate": fs,
            **{k: h[k] for k in SETTINGS}, "notch_filter_frequency": NOTCH_HZ.get(h["notch_filter_mode"], 0),
            "desired_impedance_test_frequency": h["desired_impedance_test_frequency"],
            "actual_impedance_test_frequency": h["actual_impedance_test_frequency"]}
    stim = {"stim_step_size": h["stim_step_size"], "charge_recovery_current_limit": h["recovery_current_limit"],
            "charge_recovery_target_voltage": h["recovery_target_voltage"],
            "amp_settle_mode": h["amp_settle_mode"], "charge_recovery_mode": h["charge_recovery_mode"]}
    raw = {k: v for k, v in h.items() if k != "header_bytes"}
    return {"version": "{}.{}".format(*h["version"]), "frequency_parameters": freq, "stim_parameters": stim,
            "notes": dict(zip(("note1", "note2", "note3"), h["notes"])), "reference_channel": h["reference_channel"],
            "board_dig_in_channels": [din_label(r) for r in enabled_channels(h, DIN)],
            "num_data_blocks": n_blocks, "intan": raw}


# --- probe / reader ---------------------------------------------------------------------------
def probe_rhs(path: str) -> dict:
    h, _, n_blocks = _layout(path)
    meta = _nims_note(h)
    fs = float(h["sample_rate"])
    amp = enabled_channels(h, AMP)
    first = None
    if n_blocks:
        with open(path, "rb") as fid:
            fid.seek(h["header_bytes"])
            first, = struct.unpack("<i", fid.read(4))
    _, names, t0, n = _resolve(meta, amp, first, fs, n_blocks * BLOCK)
    pub = _public_header(h, n_blocks)
    info = {k: pub[k] for k in ("frequency_parameters", "notes", "version", "num_data_blocks")}
    info.update(t0=t0, channel_names=names, file_size=os.path.getsize(path))
    if not n_blocks:
        info["warning"] = "header-only file (no data blocks)"
    info = signal_probe("rhs", len(amp), n, fs, info, bad_intervals=meta.get("bad_intervals") or (),
                        bad_channels=meta.get("bad_channels") or ())
    groups = _groups(h, block_dtype(h)) if n_blocks else {}
    if groups:
        info["outputs"] = {"out": {"kind": "signal"}, **{p: {"kind": "signal"} for p in groups}}
    return info


# other signal groups: field of the data block, channel type, µV per bit, zero
GROUPS = {"DC": ("dc", AMP, -19230.0, 512), "ADC": ("adc", ADC, 312.5, 32768), "DAC": ("dac", DAC, 312.5, 32768)}


def group_read_part(path: str, rows, start: int, stop: int, descr, header_bytes: int, n_blocks: int, field: str,
                    uv: float, zero: int) -> np.ndarray:
    """Samples start..stop of one signal group (field of the 128-sample blocks) in µV, (channels, samples)."""
    blocks = np.memmap(path, dtype=np.dtype([tuple(d) for d in descr]), mode="r", offset=header_bytes,
                       shape=(n_blocks,))
    b0, b1 = start // BLOCK, -(-stop // BLOCK)
    part = np.asarray(blocks[field][b0:b1])                    # (blocks, channels, 128)
    raw = part.transpose(1, 0, 2).reshape(part.shape[1], -1)[:, start - b0 * BLOCK: stop - b0 * BLOCK]
    if rows is not None:
        raw = raw[np.asarray(rows, int)]
    return (np.float32(uv) * (raw.astype(np.float32) - np.float32(zero))).astype(np.float32)


def _groups(h: dict, dt) -> dict:
    """{port: (field, channel records)} of the groups the file holds."""
    out = {}
    for port, (field, kind, _, _) in GROUPS.items():
        recs = enabled_channels(h, AMP if port == "DC" else kind)
        if field in dt.names and recs:
            out[port] = (field, recs)
    return out


def _group_ports(path: str, h: dict, dt, n_blocks: int, n: int, fs: float, t0: float, events) -> dict:
    out = {}
    for port, (field, recs) in _groups(h, dt).items():
        _, _, uv, zero = GROUPS[port]
        data = FileArray(path, group_read_part, shape=(len(recs), n),
                         args={"descr": dt.descr, "header_bytes": h["header_bytes"], "n_blocks": n_blocks,
                               "field": field, "uv": uv, "zero": zero})
        ids = list(range(1, len(recs) + 1))
        names = [f"{r[1] or r[0]}{' DC' if port == 'DC' else ''}" for r in recs]
        out[port] = SignalData(data=data, fs=fs, t0=t0, channels=ids, channel_names=names,
                               header={"group": port}, source=source_info(path, "rhs"), events=events,
                               electrodes=electrodes_from(ids, unit=["uV"] * len(ids)))
    return out


def _notch(data: np.ndarray, fs: float, f_notch: float, bandwidth: float = 10.0):
    """In place; same IIR (and the same first two samples) as importrhsutilities.notch_filter."""
    from scipy.signal import lfilter, lfiltic
    d = np.exp(-2.0 * np.pi * (bandwidth / 2.0) / fs)
    c = np.cos(2.0 * np.pi * f_notch / fs)
    a = (1.0 + d * d) / 2.0
    num, den = [a, -2.0 * a * c, a], [1.0, -(1.0 + d * d) * c, d * d]
    for row in data:
        x = row.astype(np.float64)
        if len(x) > 2:
            zi = lfiltic(num, den, y=[x[1], x[0]], x=[x[1], x[0]])
            row[2:] = lfilter(num, den, x[2:], zi=zi)[0]


def _events(h, din, stim_ch, stim_k, ids, t0, fs, meta) -> EventData:
    times, labels, channels, durations, kinds = [], [], [], [], []
    if din is not None:
        for r in enabled_channels(h, DIN):
            high = ((din >> int(r[2])) & 1).astype(bool)
            k = np.flatnonzero(high[1:] & ~high[:-1]) + 1
            if len(high) and high[0]:
                k = np.r_[0, k]
            times.append(t0 + k / fs)
            labels += [din_label(r)] * len(k)
            channels += [None] * len(k)
            durations += [0.0] * len(k)
            kinds += [""] * len(k)
    if len(stim_k):
        order = np.lexsort((stim_k, stim_ch))
        ch, k = stim_ch[order], stim_k[order]
        start = np.r_[True, (ch[1:] != ch[:-1]) | (np.diff(k) > stim_merge_samples(fs))]
        times.append(t0 + k[start] / fs)
        labels += [STIM_LABEL] * int(start.sum())
        channels += [ids[c] for c in ch[start]]
        durations += [0.0] * int(start.sum())
        kinds += [""] * int(start.sum())
    for ev in meta.get("events") or []:
        if isinstance(ev, (list, tuple)) and len(ev) in (2, 5) and isinstance(ev[0], (int, float)):
            times.append(np.array([float(ev[0])]))  # [time, label] or [time, label, duration, kind, channel]
            labels.append(str(ev[1]))
            full = len(ev) == 5
            durations.append(float(ev[2]) if full and isinstance(ev[2], (int, float)) else 0.0)
            kinds.append(str(ev[3]) if full and ev[3] is not None else "")
            channels.append(ev[4] if full else None)
    if not times:
        return EventData()
    return EventData(np.concatenate(times), labels=labels, channels=channels, durations=durations, kinds=kinds)


@reader("Intan RHS", extensions=["rhs"], description="Intan stimulation/recording (.rhs)", probe=probe_rhs)
def read_rhs(path: str) -> SignalData:
    h, dt, n_blocks = _layout(path)
    if not n_blocks:
        raise ValueError("RHS file has no data blocks (header-only file).")
    amp = enabled_channels(h, AMP)
    if not amp:
        raise ValueError("RHS: the file has no enabled amplifier channels.")
    meta = _nims_note(h)
    fs = float(h["sample_rate"])
    n_ch, n_file = len(amp), n_blocks * BLOCK
    with open(path, "rb") as fid:
        fid.seek(h["header_bytes"])
        first, = struct.unpack("<i", fid.read(4))
    ids, names, t0, n = _resolve(meta, amp, first, fs, n_file)

    data = np.empty((n_ch, n), np.float32)
    din = np.zeros(n, np.uint16) if "din" in dt.names else None
    stim_ch, stim_k = [], []
    gaps, last = 0, first - 1
    per = max(1, (8 << 20) // dt.itemsize)
    with open(path, "rb") as fid:
        fid.seek(h["header_bytes"])
        for b0 in range(0, n_blocks, per):
            blk = np.fromfile(fid, dtype=dt, count=min(per, n_blocks - b0))
            a = b0 * BLOCK
            m = min(len(blk) * BLOCK, n - a)
            ts = blk["t"].reshape(-1).astype(np.int64)
            gaps += int(np.count_nonzero(np.diff(np.r_[last, ts]) != 1))
            last = ts[-1]
            if m <= 0:
                continue
            raw = blk["amp"].transpose(1, 0, 2).reshape(n_ch, -1)[:, :m]
            data[:, a:a + m] = AMP_UV * (raw.astype(np.int32) - 32768)
            bi, ci, si = np.nonzero(blk["stim"] & 0xFF)
            k = a + bi * BLOCK + si
            keep = k < n
            stim_ch.append(ci[keep])
            stim_k.append(k[keep])
            if din is not None:
                din[a:a + m] = blk["din"].reshape(-1)[:m]
    if gaps:
        warn(f"RHS: {gaps} gaps in the timestamps; the time axis assumes uniform sampling.")
    notch = NOTCH_HZ.get(h["notch_filter_mode"], 0)
    if notch and h["version"][0] < 3:
        _notch(data, fs, notch)
    stim_ch = np.concatenate(stim_ch) if stim_ch else np.zeros(0, int)
    stim_k = np.concatenate(stim_k) if stim_k else np.zeros(0, int)
    events = _events(h, din, stim_ch, stim_k, ids, t0, fs, meta)
    header = _public_header(h, n_blocks)
    if meta.get("source"):
        header["original_source"] = meta["source"]
    mag, ph = CHANNEL_FIELDS.index("electrode_impedance_magnitude"), CHANNEL_FIELDS.index("electrode_impedance_phase")
    measured = [len(r) > mag and r[mag] and r[mag] > 0 for r in amp]   # 0: never measured
    electrodes = electrodes_from(ids, impedance=[r[mag] if ok else None for r, ok in zip(amp, measured)],
                                 impedance_phase=[r[ph] if ok else None for r, ok in zip(amp, measured)])
    for k, v in (meta.get("electrodes") or {}).items():   # what NIMS wrote (positions …) on top
        electrodes.setdefault(k, {}).update(v)
    x = SignalData(
        data=data, fs=fs, t0=t0, channels=ids, channel_names=names, header=header, electrodes=electrodes,
        source=source_info(path, "rhs"), history=list(meta.get("history") or []),
        bad_intervals=[[float(a), float(b)] for a, b in meta.get("bad_intervals") or []],
        bad_channels=list(meta.get("bad_channels") or []), events=events,
        recording=dict(from_intan(h, "Intan RHS"), **(meta.get("recording") or {})),
        unit=str(meta.get("unit") or "µV"), channel_units=dict(meta.get("channel_units") or {}),
    )
    groups = _group_ports(path, h, dt, n_blocks, n, fs, t0, x.events.without_channels()[0])
    return share_recording({"out": x, **groups}) if groups else x
