"""Reader: NWB 2 (.nwb). Reads the HDF5 structure directly with h5py (no pynwb needed to read).

Continuous data: the largest ElectricalSeries in /acquisition or /processing, scaled to µV with
its conversion/offset/channel_conversion; channel ids/names/bad flags from the electrodes table;
bad intervals from the standard /intervals/invalid_times table.
Spikes: files written by NIMS restore the exact Spikes/Clusters object from /scratch; other
files with only a units table give Clusters (one cluster per unit, no waveforms).
The probe reads shapes and attributes only; samples are read (in time chunks) when needed.
"""
from __future__ import annotations

import numpy as np

from nims.core.registry import reader
from nims.data import DATA_TYPES, ClusterData, DataObject, SignalData

from ._common import source_info
from ._probe import parse_meta, signal_probe

META = "scratch/nims_meta"


def _text(v):
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    if isinstance(v, np.ndarray) and v.shape == ():
        return _text(v.item())
    return v


def _values(ds, rows=None) -> list:
    arr = ds[()]
    if rows is not None:
        arr = np.asarray(arr)[rows]
    return [_text(v.item() if isinstance(v, np.generic) else v) for v in np.asarray(arr).ravel()]


def _array(ds) -> np.ndarray:
    """Dataset as numpy, with HDF5 byte strings decoded back to str."""
    a = np.asarray(ds[()])
    if a.dtype.kind in "SO":
        a = np.array([_text(v) for v in a.ravel()], dtype=str).reshape(a.shape)
    return a


def _series_list(f) -> list[str]:
    import h5py
    found = []
    for root in ("acquisition", "processing"):
        if root in f:
            f[root].visititems(lambda name, obj, root=root: found.append(f"{root}/{name}")
                               if isinstance(obj, h5py.Group)
                               and _text(obj.attrs.get("neurodata_type")) == "ElectricalSeries" else None)
    return found


def _electrodes(f, g, n_ch: int):
    """(channel ids, names, bad channel ids) of an ElectricalSeries from the electrodes table."""
    table = None
    if "electrodes" in g:
        ref = g["electrodes"].attrs.get("table")
        try:
            table = f[ref] if ref is not None else None
        except (TypeError, ValueError, KeyError):
            table = None
        rows = np.asarray(g["electrodes"][()], dtype=np.int64)
    else:
        rows = np.arange(n_ch)
    if table is None and "general/extracellular_ephys/electrodes" in f:
        table = f["general/extracellular_ephys/electrodes"]
    if table is None or len(rows) != n_ch:
        return list(range(1, n_ch + 1)), [], []
    key = "channel_id" if "channel_id" in table else "id"
    ids = _values(table[key], rows)
    names = []
    for col in ("channel_name", "label", "channel_label"):
        if col in table:
            names = [str(v) for v in _values(table[col], rows)]
            break
    bad = []
    for col in ("bad_channel", "bad"):
        if col in table:
            flags = np.asarray(table[col][()])[rows].astype(bool)
            bad = [c for c, b in zip(ids, flags) if b]
            break
    return ids, names, bad


def _invalid_times(f) -> list[list[float]]:
    if "intervals/invalid_times/start_time" not in f:
        return []
    a = f["intervals/invalid_times/start_time"][()]
    b = f["intervals/invalid_times/stop_time"][()]
    return [[float(x), float(y)] for x, y in zip(np.atleast_1d(a), np.atleast_1d(b))]


def _series_info(f, path: str) -> dict:
    g = f[path]
    d = g["data"]
    n = int(d.shape[0])
    n_ch = int(d.shape[1]) if d.ndim > 1 else 1
    if "starting_time" in g:
        t0 = float(g["starting_time"][()])
        fs = float(g["starting_time"].attrs["rate"])
    else:
        ts = g["timestamps"]
        t0 = float(ts[0]) if n else 0.0
        fs = (n - 1) / float(ts[n - 1] - ts[0]) if n > 1 else 1.0
    scale = float(d.attrs.get("conversion", 1.0)) * 1e6 * np.ones(n_ch)
    if "channel_conversion" in g:
        scale = scale * np.asarray(g["channel_conversion"][()], float)
    offset = float(d.attrs.get("offset", 0.0)) * 1e6
    ids, names, bad = _electrodes(f, g, n_ch)
    return dict(path=path, n=n, n_ch=n_ch, fs=fs, t0=t0, scale=scale, offset=offset, ids=ids, names=names,
                bad=bad, dtype=str(d.dtype), unit=_text(d.attrs.get("unit", "volts")))


def _pick_series(f) -> dict | None:
    infos = [_series_info(f, p) for p in _series_list(f)]
    return max(infos, key=lambda i: i["n"] * i["n_ch"]) if infos else None


def _header(f, info: dict | None, meta: dict) -> dict:
    h = dict(meta.get("header") or {})
    h["nwb"] = {"series": info["path"] if info else None, "all_series": _series_list(f),
                "units": "units" in f, "identifier": _text(f["identifier"][()]) if "identifier" in f else None}
    if meta.get("source"):
        h["original_source"] = meta["source"]
    return h


def probe_nwb(path: str) -> dict:
    import h5py
    with h5py.File(path, "r") as f:
        meta = parse_meta(f[META][()]) if META in f else {}
        info = _pick_series(f)
        if info is None or meta.get("kind") in ("spikes", "clusters"):
            cls = DATA_TYPES.get(meta.get("kind") or "clusters", ClusterData)
            n = f["scratch/nims_spike_channel"].shape[0] if "scratch/nims_spike_channel" in f else (
                f["units/spike_times"].shape[0] if "units/spike_times" in f else 0)
            summary = {"type": cls.label, "format": "nwb", "spikes": int(n)}
            if meta.get("channels") is not None:
                summary["channels"] = len(meta["channels"])
            return {"kind": cls.kind, "summary": summary, "header": _header(f, info, meta)}
        return signal_probe("nwb", info["n_ch"], info["n"], info["fs"], _header(f, info, meta),
                            bad_intervals=_invalid_times(f), bad_channels=info["bad"])


def _read_signal(f, info: dict, meta: dict, path: str) -> SignalData:
    d = f[info["path"]]["data"]
    n, n_ch = info["n"], info["n_ch"]
    out = np.empty((n_ch, n), np.float32)
    scale, offset = info["scale"].astype(np.float32), np.float32(info["offset"])
    plain = np.allclose(scale, 1.0) and offset == 0
    step = max(1, 2 ** 24 // max(1, n_ch))  # ~16 M values per chunk
    for a in range(0, n, step):
        blk = np.asarray(d[a:a + step], dtype=np.float32).reshape(-1, n_ch).T
        out[:, a:a + step] = blk if plain else blk * scale[:, None] + offset
    names = info["names"]
    ours = meta.get("kind") == "signal" and len(meta.get("channels") or []) == n_ch
    return SignalData(
        data=out, fs=info["fs"], t0=info["t0"],
        channels=list(meta["channels"]) if ours else info["ids"],
        channel_names=list(meta.get("channel_names") or []) if ours else (names if any(names) else []),
        header=_header(f, info, meta), source=source_info(path, "nwb"),
        history=list(meta.get("history") or []) if ours else [],
        bad_intervals=_invalid_times(f), bad_channels=info["bad"],
    )


def _read_nims_spikes(f, meta: dict, path: str) -> DataObject:
    cls = DATA_TYPES[meta["kind"]]
    arrays = {k: _array(f[f"scratch/nims_{k}"]) for k in meta.get("arrays", [])}
    kw = {k: v for k, v in meta.items() if k not in ("kind", "arrays")}
    kw["header"] = _header(f, None, meta)
    kw["source"] = source_info(path, "nwb")
    kw["bad_intervals"] = _invalid_times(f)
    return cls._from_saved(arrays, kw)


def _read_units(f, info: dict | None, path: str) -> ClusterData:
    """Foreign units table -> Clusters (one cluster per unit, numbered within its channel)."""
    u = f["units"]
    times = np.asarray(u["spike_times"][()], float)
    ends = np.asarray(u["spike_times_index"][()], np.int64)
    starts = np.concatenate([[0], ends[:-1]])
    unit_ids = _values(u["id"])
    unit_ch = list(unit_ids)
    if "electrodes" in u and "general/extracellular_ephys/electrodes" in f:
        table = f["general/extracellular_ephys/electrodes"]
        ids = _values(table["channel_id" if "channel_id" in table else "id"])
        e_rows = np.asarray(u["electrodes"][()], np.int64)
        e_end = np.asarray(u["electrodes_index"][()], np.int64)
        e_start = np.concatenate([[0], e_end[:-1]])
        unit_ch = [ids[e_rows[a]] if b > a else uid for a, b, uid in zip(e_start, e_end, unit_ids)]
    fs = info["fs"] if info else 30000.0
    spike_channel, peak, labels, metrics, per_ch = [], [], [], [], {}
    for a, b, uid, ch in zip(starts, ends, unit_ids, unit_ch):
        k = per_ch.setdefault(ch, 0)
        per_ch[ch] += 1
        spike_channel += [ch] * int(b - a)
        peak.append(np.round(times[a:b] * fs).astype(np.int64))
        labels += [k] * int(b - a)
        metrics.append({"channel": ch, "label": k, "n": int(b - a), "unit_id": uid})
    order = np.argsort(np.concatenate(peak), kind="stable") if peak else np.zeros(0, np.int64)
    peak_index = (np.concatenate(peak) if peak else np.zeros(0, np.int64))[order]
    header = _header(f, info, {})
    if not info:
        header["fs_assumed"] = True
    return ClusterData(fs=fs, channels=sorted(per_ch, key=str), header=header, source=source_info(path, "nwb"),
                       waveforms=np.zeros((len(peak_index), 0), np.float32),
                       spike_channel=np.asarray(spike_channel)[order], peak_index=peak_index,
                       labels=np.asarray(labels, np.int64)[order], features=np.zeros((len(peak_index), 2)),
                       metrics=metrics, clustering={"algorithm": "from NWB units table"},
                       bad_intervals=_invalid_times(f))


@reader("NWB", extensions=["nwb"], description="Neurodata Without Borders (.nwb)", probe=probe_nwb)
def read_nwb(path: str) -> DataObject:
    import h5py
    with h5py.File(path, "r") as f:
        meta = parse_meta(f[META][()]) if META in f else {}
        if meta.get("kind") in ("spikes", "clusters") and all(f"scratch/nims_{k}" in f for k in meta.get("arrays", [])):
            return _read_nims_spikes(f, meta, path)
        info = _pick_series(f)
        if info is not None:
            return _read_signal(f, info, meta, path)
        if "units" in f and "units/spike_times" in f:
            return _read_units(f, None, path)
        raise ValueError("NWB file has no ElectricalSeries and no units table.")
