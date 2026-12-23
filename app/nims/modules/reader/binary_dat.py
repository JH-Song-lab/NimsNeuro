"""Reader: raw binary .dat (time x channels, interleaved) described by a sidecar.

Sidecar, first found: rec.json written by the NIMS "Binary .dat" writer (sampling_frequency,
num_channels, dtype, gain_to_uV, t_start, channel ids/names, bad marks, recording events
as "event_times" / "event_labels" / "event_durations" / "event_kinds" / "event_channels"), or a Kilosort/phy
params.py in the same folder (n_channels_dat, sample_rate, dtype; gain 1). The probe only reads
the sidecar and the file size. Electrode positions (SignalData.electrodes): rec.json's "electrodes", or with a
Kilosort / Phy folder its channel_positions.npy (µm) placed on the .dat channels by channel_map.npy. The samples are left in the file (FileArray, read_part below): NIMS reads them all
at once when they fit easily in memory, else only the parts the blocks ask for (nims/framework/datatype/lazy.py).
"""
from __future__ import annotations

import ast
import json
import os
from functools import partial

import numpy as np

from nims.api import EventData, FileArray, SignalData, open_file, reader
from nims.modlib.internal.io.reader_common import electrodes_from, source_info
from nims.modlib.internal.io.reader_probe import signal_probe


def _params_py(path: str) -> dict | None:
    """Kilosort/phy params.py next to the file (only when it points at this .dat or has no dat_path)."""
    p = os.path.join(os.path.dirname(os.path.abspath(path)), "params.py")
    if not os.path.exists(p):
        return None
    vals = {}
    with open(p, encoding="utf-8", errors="replace") as fh:
        for node in ast.parse(fh.read()).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                try:
                    vals[node.targets[0].id] = ast.literal_eval(node.value)
                except ValueError:
                    pass
    if "n_channels_dat" not in vals or "sample_rate" not in vals:
        return None
    return {"sampling_frequency": float(vals["sample_rate"]), "num_channels": int(vals["n_channels_dat"]),
            "dtype": str(vals.get("dtype", "int16")), "gain_to_uV": 1.0, "offset_to_uV": 0.0,
            "t_start": 0.0, "sidecar": "params.py", "file_offset": int(vals.get("offset", 0))}


def sidecar(path: str) -> dict:
    side = os.path.splitext(path)[0] + ".json"
    if os.path.exists(side):
        with open(side, encoding="utf-8") as fh:
            d = json.load(fh)
        if "sampling_frequency" in d and "num_channels" in d:
            return dict(d, sidecar=os.path.basename(side))
    d = _params_py(path)
    if d is None:
        raise ValueError(f"{os.path.basename(path)}: no sidecar found. A raw .dat needs {os.path.basename(side)} "
                         "(sampling_frequency, num_channels, dtype, gain_to_uV) or a Kilosort params.py.")
    return d


def _shape(path: str, d: dict) -> tuple[np.dtype, int, int, int]:
    dtype = np.dtype(d.get("dtype", "int16")).newbyteorder("<")
    n_ch = int(d["num_channels"])
    offset = int(d.get("file_offset", 0))
    n = (os.path.getsize(path) - offset) // (dtype.itemsize * n_ch)
    return dtype, n_ch, int(n), offset


def _channels(d: dict, n_ch: int) -> tuple[list, list]:
    ids = list(d.get("channel_ids") or [])
    names = list(d.get("channel_names") or [])
    return (ids if len(ids) == n_ch else list(range(1, n_ch + 1))), (names if len(names) == n_ch else [])


def _units(d: dict) -> dict:
    """unit / channel_units written by NIMS (a sidecar without them: µV)."""
    return {"unit": str(d.get("unit") or "µV"), "channel_units": dict(d.get("channel_units") or {})}


def _header(d: dict) -> dict:
    h = dict(d.get("header") or {})
    h["binary"] = {k: d.get(k) for k in ("sidecar", "dtype", "gain_to_uV", "offset_to_uV", "num_channels")}
    if d.get("source"):
        h["original_source"] = d["source"]
    return h


def _events(d: dict) -> EventData:
    """Recording events of the sidecar (empty when absent or malformed; a malformed optional list is ignored)."""
    try:
        times = np.asarray(d.get("event_times") or [], dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return EventData()
    n = len(times)

    def listed(key):
        v = d.get(key)
        return v if isinstance(v, list) and len(v) == n else None
    labels = listed("event_labels")
    kinds = listed("event_kinds")
    channels = listed("event_channels")
    try:
        durations = np.asarray(listed("event_durations") or np.zeros(n), np.float64)
    except (TypeError, ValueError):
        durations = None
    return EventData(times, labels=None if labels is None else [str(s) for s in labels], durations=durations,
                     kinds=None if kinds is None else [str(s) for s in kinds],
                     channels=None if channels is None else [None if c is None else c for c in channels])


def kilosort_positions(path: str, ids: list) -> dict:
    """Electrode positions of a Kilosort / Phy folder: channel_positions.npy rows on the .dat channels given by
    channel_map.npy (0-based); {} when the folder has none (or they do not fit the channels)."""
    folder = os.path.dirname(os.path.abspath(path))
    pos_file, map_file = os.path.join(folder, "channel_positions.npy"), os.path.join(folder, "channel_map.npy")
    if not os.path.exists(pos_file):
        return {}
    try:
        xy = np.asarray(np.load(pos_file, allow_pickle=False), float).reshape(-1, 2)
        rows = np.asarray(np.load(map_file, allow_pickle=False)).ravel().astype(int) if os.path.exists(map_file) \
            else np.arange(len(xy))
    except (OSError, ValueError):
        return {}
    xs, ys = [None] * len(ids), [None] * len(ids)
    for (x, y), r in zip(xy, rows):
        if 0 <= r < len(ids):
            xs[r], ys[r] = x, y
    return electrodes_from(ids, x=xs, y=ys, frame="probe")


def probe_dat(path: str) -> dict:
    d = sidecar(path)
    _, n_ch, n, _ = _shape(path, d)
    n_ev = _events(d).n_events
    return signal_probe("dat", n_ch, n, float(d["sampling_frequency"]), _header(d),
                        bad_intervals=d.get("bad_intervals") or [], bad_channels=d.get("bad_channels") or [],
                        **({"events": n_ev} if n_ev else {}))


def _open_memmap(path: str, dtype: str, n_ch: int, n: int, offset: int):
    """The file's samples as a memory map (time × channels)."""
    return np.memmap(path, dtype=np.dtype(dtype), mode="r", offset=offset, shape=(n, n_ch))


def read_part(path: str, rows, start: int, stop: int, dtype: str, n_ch: int, n: int, offset: int,
              gain: float, off: float) -> np.ndarray:
    """Samples start..stop in µV, (channels, samples) float32 (rows: None = all)."""
    raw = open_file(path, partial(_open_memmap, dtype=dtype, n_ch=n_ch, n=n, offset=offset))[start:stop]
    blk = (raw if rows is None else raw[:, rows]).T.astype(np.float32)
    return blk if (gain == 1.0 and off == 0.0) else blk * np.float32(gain) + np.float32(off)


@reader("Binary .dat", extensions=["dat"], description="Raw binary + JSON sidecar or params.py (.dat)",
        probe=probe_dat)
def read_dat(path: str) -> SignalData:
    d = sidecar(path)
    dtype, n_ch, n, offset = _shape(path, d)
    gain, off = float(d.get("gain_to_uV", 1.0)), float(d.get("offset_to_uV", 0.0))
    data = FileArray(path, read_part, shape=(n_ch, n),
                     args={"dtype": dtype.str, "n_ch": n_ch, "n": n, "offset": offset, "gain": gain, "off": off})
    ids, names = _channels(d, n_ch)
    electrodes = dict(d.get("electrodes") or {}) or kilosort_positions(path, ids)
    return SignalData(events=_events(d), data=data, fs=float(d["sampling_frequency"]), t0=float(d.get("t_start", 0.0)),
                      channels=ids, channel_names=names, header=_header(d), source=source_info(path, "dat"),
                      history=list(d.get("history") or []), bad_intervals=list(d.get("bad_intervals") or []),
                      bad_channels=list(d.get("bad_channels") or []), electrodes=electrodes,
                      recording=dict(d.get("recording") or {}) if isinstance(d.get("recording"), dict) else {},
                      **_units(d))
