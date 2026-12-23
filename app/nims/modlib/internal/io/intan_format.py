"""Intan RHS file format: header, data-block layout and the constants of the format; shared by the Intan RHS
reader and writer (nims/modules/reader/intan_rhs.py, nims/modules/writer/intan_rhs.py)."""
from __future__ import annotations

import struct

import numpy as np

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


STIM_LABEL = "stim"  # label of a stimulation pulse event (its channel is the stimulated channel)


def stim_merge_samples(fs: float) -> int:
    return max(1, int(round(STIM_MERGE_S * fs)))
