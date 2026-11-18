"""Reader: Intan RHS (.rhs), Intan's stimulation / recording controller format.

The header is parsed here with the layout of the vendored Intan loader
(nims/modlib/external/importrhsutilities.py, the reference) and the 128-sample data blocks are read with
numpy in chunks: amplifier data in float32 µV (0.195 µV/bit). Files from RHX < 3.0 recorded with a
notch filter get the same notch the Intan loader applies (RHX >= 3.0 saves it already filtered).

Events (SignalData.event_times / event_labels, absolute seconds on the SignalData.time() clock):
  * board digital inputs: one event per rising edge (a line already high at the first sample counts),
    label "DIN<n>" (n = native channel number 1..16, i.e. DIGITAL-IN-0n), or the custom channel
    name when the channel was renamed in RHX;
  * stimulation: one event per pulse onset on each amplifier channel (non-zero current; phases or
    samples less than 1 ms apart are one pulse), label "stim ch<id>" (id = channel id, 1..n).
Not loaded: DC amplifier, board ADC/DAC and digital-out data, compliance / charge-recovery /
amp-settle flags.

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

from nims.framework.core.registry import reader
from nims.framework.core.warnings import warn
from nims.framework.datatype import SignalData

from nims.modlib.internal.io.reader_common import source_info
from nims.modlib.internal.io.reader_probe import parse_meta, signal_probe

MAGIC = 0xD69127AC
BLOCK = 128            # samples per data block
AMP_UV = 0.195         # µV per bit, offset 32768
NIMS_PREFIX = "NIMS:"  # note 3 of files written by NIMS
STIM_MERGE_S = 1e-3    # non-zero stimulation samples closer than this are one pulse
AMP, ADC, DAC, DIN, DOUT = 0, 3, 4, 5, 6  # channel signal types
SETTINGS = ("dsp_enabled", "actual_dsp_cutoff_frequency", "actual_lower_bandwidth",
            "actual_lower_settle_bandwidth", "actual_upper_bandwidth", "desired_dsp_cutoff_frequency",
            "desired_lower_bandwidth", "desired_lower_settle_bandwidth", "desired_upper_bandwidth")
CHANNEL_FIELDS = ("native_channel_name", "custom_channel_name", "native_order", "custom_order", "signal_type",
                  "channel_enabled", "chip_channel", "command_stream", "board_stream", "voltage_trigger_mode",
                  "voltage_threshold", "digital_trigger_channel", "digital_edge_polarity",
                  "electrode_impedance_magnitude", "electrode_impedance_phase")
CHANNEL_STRUCT = "<hhhhhHhhhhhff"  # the record after the two names
NOTCH_HZ = {1: 50, 2: 60}


# --- header ---------------------------------------------------------------------------------
def _qstring(fid) -> str:
    raw = fid.read(4)
    if len(raw) < 4:
        raise ValueError("RHS: the header is truncated.")
    n, = struct.unpack("<I", raw)
    if n == 0xFFFFFFFF:
        return ""
    data = fid.read(n)
    if len(data) != n:
        raise ValueError("RHS: the header is truncated (text field longer than the file).")
    return data.decode("utf-16-le", "replace")


def read_intan_header(fid) -> dict:
    """The whole RHS header as a JSON-friendly dict (channel records as lists, see CHANNEL_FIELDS)."""
    def unpack(fmt):
        size = struct.calcsize(fmt)
        raw = fid.read(size)
        if len(raw) != size:
            raise ValueError("RHS: the header is truncated.")
        return struct.unpack(fmt, raw)

    if unpack("<I")[0] != MAGIC:
        raise ValueError("Not an Intan RHS file (wrong magic number).")
    h = {"version": list(unpack("<hh"))}
    h["sample_rate"], = unpack("<f")
    h.update(zip(SETTINGS, unpack("<hffffffff")))
    h["notch_filter_mode"], = unpack("<h")
    h["desired_impedance_test_frequency"], h["actual_impedance_test_frequency"] = unpack("<ff")
    h["amp_settle_mode"], h["charge_recovery_mode"] = unpack("<hh")
    h["stim_step_size"], h["recovery_current_limit"], h["recovery_target_voltage"] = unpack("<fff")
    h["notes"] = [_qstring(fid) for _ in range(3)]
    h["dc_amplifier_data_saved"], h["eval_board_mode"] = unpack("<hh")
    h["reference_channel"] = _qstring(fid)
    groups = []
    for _ in range(unpack("<h")[0]):
        name, prefix = _qstring(fid), _qstring(fid)
        enabled, n_channels, n_amp = unpack("<hhh")
        channels = []
        if enabled > 0 and n_channels > 0:  # records are only present for enabled groups
            for _ in range(n_channels):
                channels.append([_qstring(fid), _qstring(fid), *unpack(CHANNEL_STRUCT)])
        groups.append({"name": name, "prefix": prefix, "enabled": enabled, "n_channels": n_channels,
                       "n_amp": n_amp, "channels": channels})
    h["groups"] = groups
    h["channel_fields"] = list(CHANNEL_FIELDS)
    h["header_bytes"] = fid.tell()
    return h


def enabled_channels(h: dict, signal_type: int) -> list:
    """Enabled channel records of one signal type, in file order (= data order)."""
    return [r for g in h["groups"] for r in g["channels"] if r[4] == signal_type and r[5]]


def block_dtype(h: dict) -> np.dtype:
    """numpy dtype of one 128-sample data block as the header declares it."""
    n_amp, n_adc, n_dac = (len(enabled_channels(h, t)) for t in (AMP, ADC, DAC))
    fields = [("t", "<i4", (BLOCK,))]
    if n_amp:
        fields.append(("amp", "<u2", (n_amp, BLOCK)))
        if h["dc_amplifier_data_saved"]:
            fields.append(("dc", "<u2", (n_amp, BLOCK)))
        fields.append(("stim", "<u2", (n_amp, BLOCK)))
    if n_adc:
        fields.append(("adc", "<u2", (n_adc, BLOCK)))
    if n_dac:
        fields.append(("dac", "<u2", (n_dac, BLOCK)))
    if enabled_channels(h, DIN):
        fields.append(("din", "<u2", (BLOCK,)))
    if enabled_channels(h, DOUT):
        fields.append(("dout", "<u2", (BLOCK,)))
    return np.dtype(fields)


def din_label(record) -> str:
    native, custom, order = record[0], record[1], int(record[2])
    return custom if custom and custom != native else f"DIN{order + 1}"


def stim_merge_samples(fs: float) -> int:
    return max(1, int(round(STIM_MERGE_S * fs)))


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
    return signal_probe("rhs", len(amp), n, fs, info, bad_intervals=meta.get("bad_intervals") or (),
                        bad_channels=meta.get("bad_channels") or ())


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


def _events(h, din, stim_ch, stim_k, ids, t0, fs, meta):
    times, labels = [], []
    if din is not None:
        for r in enabled_channels(h, DIN):
            high = ((din >> int(r[2])) & 1).astype(bool)
            k = np.flatnonzero(high[1:] & ~high[:-1]) + 1
            if len(high) and high[0]:
                k = np.r_[0, k]
            times.append(t0 + k / fs)
            labels += [din_label(r)] * len(k)
    if len(stim_k):
        order = np.lexsort((stim_k, stim_ch))
        ch, k = stim_ch[order], stim_k[order]
        start = np.r_[True, (ch[1:] != ch[:-1]) | (np.diff(k) > stim_merge_samples(fs))]
        times.append(t0 + k[start] / fs)
        labels += [f"stim ch{ids[c]}" for c in ch[start]]
    for ev in meta.get("events") or []:
        if isinstance(ev, (list, tuple)) and len(ev) == 2 and isinstance(ev[0], (int, float)):
            times.append(np.array([float(ev[0])]))
            labels.append(str(ev[1]))
    if not times:
        return np.zeros(0), []
    t = np.concatenate(times)
    order = np.argsort(t, kind="stable")
    return t[order], [labels[i] for i in order]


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
    times, labels = _events(h, din, stim_ch, stim_k, ids, t0, fs, meta)
    header = _public_header(h, n_blocks)
    if meta.get("source"):
        header["original_source"] = meta["source"]
    return SignalData(
        data=data, fs=fs, t0=t0, channels=ids, channel_names=names, header=header,
        source=source_info(path, "rhs"), history=list(meta.get("history") or []),
        bad_intervals=[[float(a), float(b)] for a, b in meta.get("bad_intervals") or []],
        bad_channels=list(meta.get("bad_channels") or []), event_times=times, event_labels=labels,
    )
