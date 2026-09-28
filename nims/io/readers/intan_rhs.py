"""Reader: Intan RHS (.rhs). Uses the vendored Intan loader.

The probe reads the header, the data size and the first timestamp only (no samples).
"""
import os
import struct

import numpy as np

from nims.core.registry import reader
from nims.data import SignalData

from ._common import small_header, source_info
from ._probe import quiet, signal_probe


def probe_rhs(path: str) -> dict:
    from nims.io.vendor import importrhsutilities as rhs
    with open(path, "rb") as fid, quiet():
        header = rhs.read_header(fid)
        present, _, n_blocks, n = rhs.calculate_data_size(header, path, fid)
        first = fid.read(4)
    fs = float(header["sample_rate"])
    amp = header.get("amplifier_channels", [])
    t0 = struct.unpack("<i", first)[0] / fs if present and len(first) == 4 else 0.0
    info = {"frequency_parameters": header.get("frequency_parameters"), "notes": header.get("notes"),
            "version": header.get("version"), "num_data_blocks": n_blocks, "t0": t0,
            "channel_names": [c.get("custom_channel_name") or c.get("native_channel_name", "") for c in amp],
            "file_size": os.path.getsize(path)}
    if not present:
        info["warning"] = "header-only file (no data blocks)"
    return signal_probe("rhs", len(amp), n, fs, info)


@reader("Intan RHS", extensions=["rhs"], description="Intan stimulation/recording (.rhs)", probe=probe_rhs)
def read_rhs(path: str) -> SignalData:
    from nims.io.vendor import importrhsutilities
    result, present = importrhsutilities.load_file(path)
    if not present:
        raise ValueError("RHS file has no data blocks (header-only file).")
    amp = result["amplifier_channels"]
    data = np.asarray(result["amplifier_data"], dtype=np.float32)
    fs = float(result["frequency_parameters"]["amplifier_sample_rate"])
    t = result.get("t")
    return SignalData(
        data=data, fs=fs, t0=float(t[0]) if t is not None and len(t) else 0.0,
        channels=list(range(1, data.shape[0] + 1)),
        channel_names=[c.get("custom_channel_name") or c.get("native_channel_name", "") for c in amp],
        header=small_header(result), source=source_info(path, "rhs"),
    )
