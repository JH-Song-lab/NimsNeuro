"""Writer: MATLAB .mat (every block type). Needs scipy; h5py for files > 2 GB.

MATLAB sees plain variables: data (channels x samples, µV), fs, t0, channels, channel_names,
bad_intervals (k x 2 s), bad_channels, event_times (1 x k, s, same clock as t0: sample i is at
t0 + (i-1)/fs), event_labels (1 x k cell), event_kinds (cell, when given) and event_channels (1 x k, channel id,
NaN = common event; when given) for the recording events, and, for other types, their
arrays (waveforms, labels, ...). `nims_meta` (JSON text) lets the NIMS MATLAB reader restore the exact
object (event times as float64, labels from the JSON, so they are exact; nothing is lost).

version "auto" writes MATLAB v5/v7 format (scipy.io.savemat, no compression) unless an array is
2 GB or larger (v5 limit), then MATLAB v7.3 (HDF5, written with h5py; cell arrays are left out there,
channel and event names are still in nims_meta). version "5" / "7.3" force a format.
"""
from __future__ import annotations

import json
import time

import numpy as np

from nims.api import DataObject, EventData, writer
from nims.modlib.internal.io.writer_meta import META_KEY, all_int_ids, nims_meta

V5_LIMIT = 2 ** 31 - 2 ** 20  # bytes per variable (leave room for the tag)


def _cell(values) -> np.ndarray:
    arr = np.empty((1, len(values)), dtype=object)
    for i, v in enumerate(values):
        arr[0, i] = str(v)
    return arr


def _variables(obj: DataObject) -> tuple[dict, dict]:
    arrays = {k: np.asarray(v) for k, v in obj._arrays().items()}
    # text arrays (e.g. spike channels with text ids): a MATLAB char matrix pads them with spaces (v5) and v7.3 has no
    # place for them, so their exact values ride in the JSON; MATLAB sees them as a cell of strings
    texts = {k: a for k, a in arrays.items() if a.dtype.kind in "USO"}
    arrays = {k: a for k, a in arrays.items() if k not in texts}
    meta = nims_meta(obj)
    meta["arrays"] = {k: [list(a.shape), str(a.dtype)] for k, a in arrays.items()}
    if texts:
        meta["text_arrays"] = {k: [list(a.shape), [str(v) for v in a.ravel().tolist()]] for k, a in texts.items()}
    extra = {}
    if hasattr(obj, "fs"):
        extra["fs"] = float(obj.fs)
    if hasattr(obj, "t0"):
        extra["t0"] = float(obj.t0)
    if hasattr(obj, "channels"):
        extra["channels"] = (np.asarray(obj.channels, float) if all_int_ids(obj.channels) else _cell(obj.channels))
        extra["channel_names"] = _cell(obj.channel_names)
        extra["bad_intervals"] = np.asarray(obj.bad_intervals, float).reshape(-1, 2)
        extra["bad_channels"] = (np.asarray(obj.bad_channels, float) if all_int_ids(obj.bad_channels)
                                 else _cell(obj.bad_channels))
    if isinstance(getattr(obj, "events", None), EventData):  # the event texts, readable in MATLAB
        extra["event_labels"] = _cell(obj.events.labels)  # event_times is one of the arrays
        if any(obj.events.kind_names):
            extra["event_kinds"] = _cell(obj.events.kinds)
        if obj.events.n_channel_events:  # channel id of each event, NaN = a common event
            chans = obj.events.event_channels
            extra["event_channels"] = (np.array([np.nan if c is None else float(c) for c in chans]).reshape(1, -1)
                                       if all_int_ids([c for c in chans if c is not None]) else
                                       _cell(["" if c is None else c for c in chans]))
    variables = dict(arrays)
    variables.update({k: _cell(a.ravel().tolist()) for k, a in texts.items()})
    variables.update({k: v for k, v in extra.items() if k not in variables})
    variables[META_KEY] = json.dumps(meta)
    return variables, arrays


_CLASSES = {"float64": "double", "float32": "single", "int8": "int8", "int16": "int16", "int32": "int32",
            "int64": "int64", "uint8": "uint8", "uint16": "uint16", "uint32": "uint32", "uint64": "uint64"}


def _v73_header() -> bytes:
    text = (f"MATLAB 7.3 MAT-file, Platform: PCWIN64, Created on: {time.strftime('%a %b %d %H:%M:%S %Y')} "
            f"HDF5 schema 1.00 .").encode("ascii")
    return text.ljust(116, b" ") + b"\0" * 8 + b"\x00\x02IM"


def write_v73(path: str, variables: dict):
    """Minimal MATLAB v7.3 writer: numeric/logical arrays and char strings (cells are skipped)."""
    import h5py
    with h5py.File(path, "w", userblock_size=512) as f:
        for name, v in variables.items():
            if isinstance(v, np.ndarray) and v.dtype.kind == "U" and v.ndim == 0:
                v = str(v)  # e.g. TableData's table_json
            if isinstance(v, str):
                codes = np.frombuffer(v.encode("utf-16-le"), np.uint16).reshape(-1, 1)  # 1 x n char in MATLAB
                ds = f.create_dataset(name, data=codes)
                ds.attrs["MATLAB_class"] = np.bytes_("char")
                ds.attrs["MATLAB_int_decode"] = np.int32(2)
                continue
            a = np.asarray(v)
            if a.dtype == object:
                continue
            cls = "logical" if a.dtype == bool else _CLASSES.get(str(a.dtype))
            if cls is None:
                a, cls = a.astype(np.float64), "double"
            a = a.astype(np.uint8) if cls == "logical" else a
            a = a.reshape(1, -1) if a.ndim < 2 else a
            if a.size == 0:
                ds = f.create_dataset(name, data=np.array(a.shape[::-1], np.uint64))
                ds.attrs["MATLAB_empty"] = np.uint8(1)
            else:
                ds = f.create_dataset(name, data=a.T)  # HDF5 is row-major, MATLAB column-major
            ds.attrs["MATLAB_class"] = np.bytes_(cls)
            if cls == "logical":
                ds.attrs["MATLAB_int_decode"] = np.int32(1)
    with open(path, "r+b") as fh:
        fh.write(_v73_header().ljust(512, b"\0"))


@writer("MATLAB .mat", extension="mat", data_types=(DataObject,),
        description="MATLAB (.mat; v7.3/HDF5 above 2 GB)", options={"version": "auto"})
def write_mat(obj: DataObject, path: str, version: str = "auto"):
    variables, arrays = _variables(obj)
    big = any(a.nbytes >= V5_LIMIT for a in arrays.values())
    if str(version) == "7.3" or (str(version) == "auto" and big):
        write_v73(path, variables)
        return
    if big:
        raise ValueError("An array is larger than 2 GB: MATLAB v5 cannot hold it; use version='7.3' (or NWB).")
    from scipy.io import savemat
    savemat(path, variables, do_compression=False, oned_as="row")
