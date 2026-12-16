"""Reader: MATLAB .mat (v5/v7 via scipy, v7.3/HDF5 via h5py).

Files written by NIMS (a `nims_meta` variable) restore the exact data object of any type.
Other files: the largest numeric 2-D variable is the signal (samples along the longer axis, µV
assumed); the sampling rate comes from a scalar named fs / srate / sample_rate / sampling_rate
(...), else from a time vector (t / time / timestamps), else 1000 Hz is assumed. Channel names
come from a cell named channel_names / ch_names / labels. A 1x1 struct with data + srate/fs fields
(EEGLAB EEG) also works. The probe reads variable shapes only (plus the scalar rate).
"""
from __future__ import annotations

import dataclasses

import numpy as np

from nims.api import DATA_TYPES, DataObject, SignalData, reader
from nims.modlib.internal.io.reader_common import source_info
from nims.modlib.internal.io.reader_probe import parse_meta, signal_probe

META = "nims_meta"
FS_NAMES = {"fs", "srate", "sr", "samplerate", "sample_rate", "sampling_rate", "samplingrate",
            "sampling_frequency", "samplingfrequency", "sfreq", "fsample", "fsamp", "rate"}
TIME_NAMES = {"t", "time", "times", "timestamps", "time_s", "tvec"}
NAME_NAMES = {"channel_names", "ch_names", "chan_names", "channelnames", "labels", "channel_labels"}
NUMERIC = {"double", "single", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"}


# --- file access (v5 and v7.3) -------------------------------------------------
def is_v73(path: str) -> bool:
    with open(path, "rb") as fh:
        head = fh.read(128)
    if head.startswith(b"MATLAB 7.3"):
        return True
    import h5py
    return h5py.is_hdf5(path)


def _h5_value(ds):
    cls = ds.attrs.get("MATLAB_class", b"")
    cls = cls.decode() if isinstance(cls, bytes) else str(cls)
    if ds.attrs.get("MATLAB_empty"):
        return np.zeros(tuple(int(v) for v in np.asarray(ds[()]).ravel()[::-1]))
    v = ds[()]
    if cls == "char":
        return "".join(chr(c) for c in np.asarray(v).T.ravel())
    v = np.asarray(v).T
    return v.astype(bool) if cls == "logical" else v


def variables(path: str) -> dict[str, tuple[tuple, str]]:
    """{name: (MATLAB shape, class)} without reading any data."""
    if is_v73(path):
        import h5py
        out = {}
        with h5py.File(path, "r") as f:
            for name, obj in f.items():
                if name.startswith("#") or not isinstance(obj, h5py.Dataset):
                    out.setdefault(name, ((1, 1), "struct"))
                    continue
                cls = obj.attrs.get("MATLAB_class", b"")
                cls = cls.decode() if isinstance(cls, bytes) else str(cls)
                shape = (tuple(int(v) for v in np.asarray(obj[()]).ravel()[::-1]) if obj.attrs.get("MATLAB_empty")
                         else tuple(obj.shape[::-1]))
                out[name] = (shape, cls)
        return out
    from scipy.io import whosmat
    return {name: (tuple(shape), cls) for name, shape, cls in whosmat(path)}


def load_vars(path: str, names) -> dict:
    names = [n for n in names if n]
    if not names:
        return {}
    if is_v73(path):
        import h5py
        with h5py.File(path, "r") as f:
            return {n: _h5_value(f[n]) for n in names if n in f and not n.startswith("#")}
    from scipy.io import loadmat
    return {k: v for k, v in loadmat(path, variable_names=names).items() if not k.startswith("__")}


def _meta(path: str, vars_: dict) -> dict:
    if META not in vars_:
        return {}
    v = load_vars(path, [META]).get(META)
    if isinstance(v, np.ndarray):
        v = "".join(np.asarray(v).ravel().tolist()) if v.dtype.kind == "U" else v
    return parse_meta(v)


# --- generic heuristic ----------------------------------------------------------
def _find(vars_: dict, names: set, test) -> str | None:
    return next((n for n, (shape, cls) in vars_.items() if n.lower() in names and test(shape, cls)), None)


def pick(vars_: dict) -> dict:
    """Which variables hold the signal, rate, time and channel names (shapes only)."""
    cands = [(n, s) for n, (s, c) in vars_.items()
             if c in NUMERIC and len(s) == 2 and max(s) > 1 and n.lower() not in TIME_NAMES | FS_NAMES]
    if not cands:
        return {}
    name, shape = max(cands, key=lambda ns: (int(np.prod(ns[1])), ns[1][0] > 1 and ns[1][1] > 1))
    samples_on_rows = shape[0] > shape[1]
    n_ch, n = (shape[1], shape[0]) if samples_on_rows else (shape[0], shape[1])
    return dict(data=name, transpose=samples_on_rows, n_ch=int(n_ch), n=int(n),
                fs=_find(vars_, FS_NAMES, lambda s, c: c in NUMERIC and int(np.prod(s)) == 1),
                time=_find(vars_, TIME_NAMES, lambda s, c: c in NUMERIC and max(s) == n and min(s) == 1),
                names=_find(vars_, NAME_NAMES, lambda s, c: c == "cell" and max(s) == n_ch))


def _scalar(v) -> float | None:
    try:
        return float(np.asarray(v, float).ravel()[0])
    except (TypeError, ValueError, IndexError):
        return None


def _cell_strings(v) -> list[str]:
    out = []
    for item in np.asarray(v, dtype=object).ravel():
        item = np.asarray(item).ravel()
        out.append(str(item[0]) if item.size else "")
    return out


# --- probe / read ----------------------------------------------------------------
def probe_mat(path: str) -> dict:
    vars_ = variables(path)
    header = {"variables": {n: f"{'x'.join(map(str, s))} {c}" for n, (s, c) in vars_.items()}}
    meta = _meta(path, vars_)
    if meta.get("kind"):
        kind = meta["kind"]
        header["meta"] = {k: v for k, v in meta.items() if k != "header"}
        if kind == "signal" and "data" in meta.get("arrays", {}):
            n_ch, n = meta["arrays"]["data"][0]
            ev = (meta["arrays"].get("event_times") or [[0]])[0]
            extra = {"events": int(np.prod(ev))} if int(np.prod(ev)) else {}
            return signal_probe("mat", n_ch, n, meta.get("fs"), header, bad_intervals=meta.get("bad_intervals") or [],
                                bad_channels=meta.get("bad_channels") or [], **extra)
        cls = DATA_TYPES.get(kind, DataObject)
        return {"kind": kind, "summary": {"type": cls.label, "format": "mat",
                                          "channels": len(meta.get("channels") or [])}, "header": header}
    p = pick(vars_)
    if not p:
        return {"kind": "signal", "summary": {"type": SignalData.label, "format": "mat",
                                              "probe": "no numeric matrix at top level (struct?)"}, "header": header}
    fs = _scalar(load_vars(path, [p["fs"]]).get(p["fs"])) if p["fs"] else None
    header["data_variable"] = p["data"]
    if not fs and not p["time"]:
        header["fs_assumed"] = True
        fs = 1000.0
    return signal_probe("mat", p["n_ch"], p["n"], fs, header)


def _read_nims(path: str, vars_: dict, meta: dict) -> DataObject:
    specs = meta.pop("arrays", {})
    loaded = load_vars(path, list(specs))
    arrays = {k: np.asarray(loaded[k]).reshape(shape).astype(dtype, copy=False)
              for k, (shape, dtype) in specs.items()}
    for k, (shape, values) in (meta.pop("text_arrays", None) or {}).items():   # exact text arrays (writer docstring)
        arrays[k] = np.array(values, dtype=str).reshape(shape)
    cls = DATA_TYPES[meta.pop("kind")]
    if "header" in {f.name for f in dataclasses.fields(cls)}:  # EventData / TableData have none
        header = dict(meta.get("header") or {})
        if meta.get("source"):
            header["original_source"] = meta["source"]
        meta["header"] = header
    meta["source"] = source_info(path, "mat")
    return cls._from_saved(arrays, meta)


def _read_struct(path: str) -> SignalData:
    from scipy.io import loadmat
    m = loadmat(path, squeeze_me=True, struct_as_record=False)
    for name, v in m.items():
        if name.startswith("__") or not hasattr(v, "_fieldnames"):
            continue
        fields = {f.lower(): f for f in v._fieldnames}
        fs_key = next((fields[k] for k in fields if k in FS_NAMES), None)
        if "data" in fields and fs_key:
            data = np.asarray(getattr(v, fields["data"]), np.float32)
            data = data.reshape(data.shape[0], -1) if data.ndim > 2 else np.atleast_2d(data)
            t0 = _scalar(getattr(v, fields["xmin"])) if "xmin" in fields else None  # EEGLAB start time
            return SignalData(data=data, fs=float(getattr(v, fs_key)), t0=t0 or 0.0,
                              channels=list(range(1, data.shape[0] + 1)),
                              header={"struct": name, "fields": list(v._fieldnames)}, source=source_info(path, "mat"))
    raise ValueError("No numeric matrix or struct with data + sampling rate found in the .mat file.")


@reader("MATLAB", extensions=["mat"], description="MATLAB (.mat, NIMS export or data matrix + fs)",
        probe=probe_mat)
def read_mat(path: str) -> DataObject:
    vars_ = variables(path)
    meta = _meta(path, vars_)
    if meta.get("kind") in DATA_TYPES:
        return _read_nims(path, vars_, meta)
    p = pick(vars_)
    if not p:
        return _read_struct(path)
    v = load_vars(path, [p["data"], p["fs"], p["time"], p["names"]])
    data = np.asarray(v[p["data"]], dtype=np.float32)
    data = np.ascontiguousarray(data.T) if p["transpose"] else data
    header = {"data_variable": p["data"], "variables": sorted(vars_), "units": "assumed µV"}
    fs = _scalar(v.get(p["fs"])) if p["fs"] else None
    t0 = 0.0
    if p["time"]:
        t = np.asarray(v[p["time"]], float).ravel()
        t0 = float(t[0])
        if not fs and len(t) > 1:
            fs = (len(t) - 1) / float(t[-1] - t[0])
    if not fs:
        fs, header["fs_assumed"] = 1000.0, True
    names = _cell_strings(v[p["names"]]) if p["names"] else []
    return SignalData(data=data, fs=fs, t0=t0, channels=list(range(1, data.shape[0] + 1)), channel_names=names,
                      header=header, source=source_info(path, "mat"))
