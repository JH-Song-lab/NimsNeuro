"""Reader: NWB 2 (.nwb). Reads the HDF5 structure directly with h5py (no pynwb needed to read).

Continuous data: the largest ElectricalSeries in /acquisition or /processing (port "out"); every other
ElectricalSeries (LFP, filtered data, a second probe …) is one more output of the data block, named after the
series or its container ("LFP"), with the common events; all scaled to µV with
its conversion/offset/channel_conversion; channel ids/names/bad flags from the electrodes table, and per channel
(SignalData.electrodes) its position on the probe (rel_x / rel_y / rel_z, µm by convention), location, group and
impedance (imp, ohms) when the table has them; x / y / z (a place in the brain) go in as brain_x / brain_y / brain_z;
bad intervals from the standard /intervals/invalid_times table.
Recording events (SignalData.events, used by the Events block's "From recording"
source) are collected from:
  * /intervals/trials and every other TimeIntervals table in /intervals (not invalid_times): one event
    per row at its start_time lasting to its stop_time, labelled by a text column such as "condition" /
    "trial_type" / "stimulus" when there is one, else by the table name ("trial", "epochs", …);
  * AnnotationSeries (label = the annotation text), EventsTable (NWB 2.9+ core and ndx-events; its duration
    column when it has one), ndx-events Events / TTLs / LabeledEvents (label = the label text, the TTL value
    or the series name), and IntervalSeries (onsets only) anywhere in /events, /acquisition, /processing or
    /stimulus.
  The event's kind is the name of the table / series it came from. The EventsTable "events" written by the
  NIMS NWB writer (description NIMS_EVENTS_TABLE_DESCRIPTION) gives every fact back exactly (labels as they
  are, empty ones included; kind; channel = the signal's channel id); the older NIMS AnnotationSeries
  "events" gives its labels exactly.
Anything unreadable is skipped: events never stop the signal from loading.
Spikes: files written by NIMS restore the exact Spikes/Clusters object from /scratch; other
files with only a units table give Clusters (one cluster per unit, no waveforms). A units table next to an
ElectricalSeries is the data block's second output "units" (Clusters, the signal's rate).
The probe reads shapes and attributes only. The signal's samples are left in the file (FileArray, read_part
below): NIMS reads them all at once when they fit easily in memory, else only the parts the blocks ask for
(nims/framework/datatype/lazy.py). The file stays open with an HDF5 chunk cache of CHUNK_CACHE bytes, so parts
read again soon are not decompressed again.
"""
from __future__ import annotations

import numpy as np

from nims.api import (ClusterData, DATA_TYPES, DataObject, EventData, FileArray, SignalData, microvolt_factor,
                      open_file, reader, warn)
from nims.modlib.internal.io.nwb_names import NIMS_EVENTS_DESCRIPTION, NIMS_EVENTS_TABLE_DESCRIPTION
from nims.modlib.internal.io.recording_info import from_nwb, share_recording
from nims.modlib.internal.io.sorted_units import probe_with_units, with_units
from nims.modlib.internal.io.writer_meta import channel_from_text
from nims.modlib.internal.io.reader_common import electrodes_from, source_info
from nims.modlib.internal.io.reader_probe import parse_meta, signal_probe

META = "scratch/nims_meta"
CHUNK_CACHE = 64 * 1024 ** 2   # bytes of decompressed HDF5 chunks kept per open file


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
    """(channel ids, names, bad channel ids, electrodes) of an ElectricalSeries from the electrodes table."""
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
        return list(range(1, n_ch + 1)), [], [], {}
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
    return ids, names, bad, _electrode_columns(table, rows, ids)


def _electrode_columns(table, rows, ids) -> dict:
    """SignalData.electrodes from the electrodes table's standard columns (never raises)."""
    def col(name):
        try:
            if name not in table or not hasattr(table[name], "shape") or table[name].shape[:1] != (len(table["id"]),):
                return None
            return [_text(v) for v in np.asarray(table[name][()])[rows]]
        except Exception:
            return None
    has_rel = col("rel_x") is not None and col("rel_y") is not None
    try:
        return electrodes_from(ids, x=col("rel_x"), y=col("rel_y"), z=col("rel_z"),
                               frame="probe" if has_rel else None, location=col("location"),
                               group=col("group_name"), impedance=col("imp"), brain_x=col("x"),
                               brain_y=col("y"), brain_z=col("z"), filtering=col("filtering"))
    except Exception:
        return {}


def _invalid_times(f) -> list[list[float]]:
    if "intervals/invalid_times/start_time" not in f:
        return []
    a = f["intervals/invalid_times/start_time"][()]
    b = f["intervals/invalid_times/stop_time"][()]
    return [[float(x), float(y)] for x, y in zip(np.atleast_1d(a), np.atleast_1d(b))]


LABEL_COLUMNS = ("condition", "trial_type", "stimulus", "stim", "label", "event", "type", "name", "description")
EVENT_TYPES = ("AnnotationSeries", "Events", "TTLs", "LabeledEvents", "EventsTable", "IntervalSeries")
MAX_EVENTS = 1_000_000


def _row_texts(table, n: int) -> list[str] | None:
    """A text column of a TimeIntervals table usable as event label (None if there is none)."""
    cols = [c for c in LABEL_COLUMNS if c in table] + sorted(c for c in table if c not in LABEL_COLUMNS)
    for c in cols:
        if c in ("id", "start_time", "stop_time", "tags", "timeseries") or c.endswith("_index"):
            continue
        ds = table[c]
        if not hasattr(ds, "shape") or ds.shape != (n,) or ds.dtype.kind not in "SOU":
            continue
        return [str(_text(v)) for v in ds[()]]
    return None


def _interval_events(f) -> list[tuple]:
    import h5py
    out = []
    if "intervals" not in f:
        return out
    for name, g in f["intervals"].items():
        if name == "invalid_times" or not isinstance(g, h5py.Group) or "start_time" not in g:
            continue
        starts = np.atleast_1d(np.asarray(g["start_time"][()], np.float64))
        stops = np.atleast_1d(np.asarray(g["stop_time"][()], np.float64)) if "stop_time" in g else starts
        if stops.shape != starts.shape:
            stops = starts
        texts = _row_texts(g, len(starts))
        default = "trial" if name == "trials" else name
        out += [(float(t), texts[i] if texts and texts[i] else default, max(float(stops[i] - t), 0.0), name, None)
                for i, t in enumerate(starts)]
    return out


def _column(g, name, n):
    """A 1-D column of an EventsTable with one value per row (None when absent or of another length)."""
    if name not in g or not hasattr(g[name], "shape") or g[name].shape != (n,):
        return None
    return g[name][()]


def _cell_text(col, i) -> str:
    return "" if col is None else str(_text(col[i]))


def _series_events(name: str, g, ids) -> list[tuple]:
    """(time, label, duration, kind, channel) of the events of one table / series."""
    kind = _text(g.attrs.get("neurodata_type"))
    base = name.rsplit("/", 1)[-1]
    if kind == "EventsTable" and "timestamp" in g:  # NWB 2.9+ core / ndx-events >= 0.3: one row per event
        t = np.atleast_1d(np.asarray(g["timestamp"][()], np.float64))
        n = len(t)
        dur = _column(g, "duration", n)
        dur = np.zeros(n) if dur is None else np.nan_to_num(np.asarray(dur, np.float64))
        if _text(g.attrs.get("description")) == NIMS_EVENTS_TABLE_DESCRIPTION:  # written by NIMS: exact
            labels, kinds, chans = (_column(g, c, n) for c in ("label", "kind", "channel"))
            return [(float(t[i]), _cell_text(labels, i), float(dur[i]), _cell_text(kinds, i),
                     channel_from_text(_cell_text(chans, i), ids)) for i in range(n)]
        texts = _row_texts(g, n)
        return [(float(x), texts[i] if texts and texts[i] else base, float(dur[i]), base, None)
                for i, x in enumerate(t)]
    if "timestamps" not in g:
        return []
    t = np.atleast_1d(np.asarray(g["timestamps"][()], np.float64))
    if kind == "IntervalSeries" and "data" in g:
        d = np.atleast_1d(np.asarray(g["data"][()]))
        return [(float(x), base, 0.0, base, None) for x, v in zip(t, d) if v > 0]
    if kind == "LabeledEvents" and "data" in g:
        idx = np.atleast_1d(np.asarray(g["data"][()]))
        names = [str(_text(v)) for v in g.attrs.get("labels", [])] if "labels" in g.attrs else []
        return [(float(x), names[int(i)] if 0 <= int(i) < len(names) and names[int(i)] else f"{base} {int(i)}",
                 0.0, base, None) for x, i in zip(t, idx)]
    if "data" in g and g["data"].shape == t.shape:
        d = g["data"][()]
        if np.asarray(d).dtype.kind in "SOU":
            exact = _text(g.attrs.get("description")) == NIMS_EVENTS_DESCRIPTION
            return [(float(x), str(_text(v)) if exact else (str(_text(v)) or base), 0.0, "" if exact else base, None)
                    for x, v in zip(t, np.atleast_1d(d))]
        if kind == "TTLs":
            return [(float(x), f"{base} {_text(v)}", 0.0, base, None) for x, v in zip(t, np.atleast_1d(d))]
    return [(float(x), base, 0.0, base, None) for x in t]


def _events(f, ids=()) -> EventData:
    """The events stored in the file (see module docstring); never raises. `ids`: the signal's channel ids."""
    import h5py
    found = []
    try:
        found += _interval_events(f)
    except Exception:
        pass
    groups = []
    for root in ("events", "acquisition", "processing", "stimulus"):
        try:
            if root in f and isinstance(f[root], h5py.Group):
                f[root].visititems(lambda name, obj, root=root: groups.append((f"{root}/{name}", obj))
                                   if isinstance(obj, h5py.Group)
                                   and _text(obj.attrs.get("neurodata_type")) in EVENT_TYPES else None)
        except Exception:
            continue
    for name, g in groups:
        try:
            found += _series_events(name, g, ids)
        except Exception:
            continue
        if len(found) > MAX_EVENTS:
            break
    found = sorted(found[:MAX_EVENTS], key=lambda e: (e[0], e[1]))
    return EventData([e[0] for e in found], labels=[e[1] for e in found], durations=[e[2] for e in found],
                     kinds=[e[3] for e in found], channels=[e[4] for e in found])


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
    unit = _text(d.attrs.get("unit", "volts")).strip()
    factor = microvolt_factor(unit)
    volts = factor is not None
    to_uv = factor if volts else 1.0       # voltages are read as µV; another unit (a TimeSeries in °, g …) as it is
    scale = float(d.attrs.get("conversion", 1.0)) * to_uv * np.ones(n_ch)
    if "channel_conversion" in g:
        scale = scale * np.asarray(g["channel_conversion"][()], float)
    offset = float(d.attrs.get("offset", 0.0)) * to_uv
    ids, names, bad, electrodes = _electrodes(f, g, n_ch)
    return dict(path=path, n=n, n_ch=n_ch, fs=fs, t0=t0, scale=scale, offset=offset, ids=ids, names=names,
                bad=bad, electrodes=electrodes, dtype=str(d.dtype), unit=unit, read_unit="µV" if volts else unit)


def _pick_series(f) -> dict | None:
    infos = [_series_info(f, p) for p in _series_list(f)]
    return max(infos, key=lambda i: i["n"] * i["n_ch"]) if infos else None


def _other_series(f, main: dict) -> dict:
    """{port: series info} of the ElectricalSeries besides the main one: the port is the series' name, or its
    container's ("LFP", "FilteredEphys") when the series has the generic name "ElectricalSeries"."""
    out = {}
    for p in _series_list(f):
        if p == main["path"]:
            continue
        parts = p.split("/")
        name = parts[-1] if parts[-1] != "ElectricalSeries" or len(parts) < 3 else parts[-2]
        port, k = name, 2
        while port in out or port in ("out", "units"):
            port, k = f"{name} {k}", k + 1
        try:
            out[port] = _series_info(f, p)
        except Exception:
            continue
    return out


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
        n_ev = _events(f).n_events
        extra = {"events": n_ev} if n_ev else {}
        n_spikes = f["units/spike_times"].shape[0] if "units/spike_times" in f else 0
        probe = signal_probe("nwb", info["n_ch"], info["n"], info["fs"], _header(f, info, meta),
                             bad_intervals=_invalid_times(f), bad_channels=info["bad"], **extra)
        others = _other_series(f, info)
        if others:
            probe["outputs"] = {"out": {"kind": "signal"}, **{p: {"kind": "signal"} for p in others}}
        return probe_with_units(probe, n_spikes)


def _open_h5(path: str):
    import h5py
    return h5py.File(path, "r", rdcc_nbytes=CHUNK_CACHE, rdcc_nslots=10007)


def read_part(path: str, rows, start: int, stop: int, series: str, n_ch: int, scale, offset: float) -> np.ndarray:
    """Samples start..stop of the ElectricalSeries `series` in µV, (channels, samples) float32 (rows: None = all)."""
    d = open_file(path, _open_h5)[series]["data"]
    scale, offset = np.asarray(scale, np.float32), np.float32(offset)
    if rows is not None and d.ndim == 2 and len(set(rows)) <= n_ch // 2:     # a few channels: only their columns
        cols = sorted(set(int(r) for r in rows))                              # h5py: increasing, no repeats
        part = np.asarray(d[start:stop, cols], dtype=np.float32).T
        blk, scale = part[[cols.index(int(r)) for r in rows]], scale[rows]
    else:
        blk = np.asarray(d[start:stop], dtype=np.float32).reshape(-1, n_ch).T
        if rows is not None:
            blk, scale = blk[rows], scale[rows]
    return blk if np.allclose(scale, 1.0) and offset == 0 else blk * scale[:, None] + offset


def _read_signal(f, info: dict, meta: dict, path: str, events=None) -> SignalData:
    """The ElectricalSeries of `info`, samples left in the file. `events`: given for the other series (the
    main one reads the file's events)."""
    d = f[info["path"]]["data"]
    n, n_ch = info["n"], info["n_ch"]
    out = FileArray(path, read_part, shape=(n_ch, n), chunk=d.chunks[0] if d.chunks else None,
                    args={"series": info["path"] + "", "n_ch": n_ch,
                          "scale": np.asarray(info["scale"], np.float32), "offset": float(info["offset"])})
    names = info["names"]
    ours = meta.get("kind") == "signal" and len(meta.get("channels") or []) == n_ch
    ids = list(meta["channels"]) if ours else info["ids"]
    return SignalData(
        data=out, fs=info["fs"], t0=info["t0"],
        channels=ids,
        channel_names=list(meta.get("channel_names") or []) if ours else (names if any(names) else []),
        header=_header(f, info, meta), source=source_info(path, "nwb"),
        history=list(meta.get("history") or []) if ours else [],
        bad_intervals=_invalid_times(f), bad_channels=info["bad"],
        events=_events(f, ids) if events is None else events,
        recording=dict(from_nwb(f, info["path"]), **(meta.get("recording") or {} if ours else {})),
        electrodes=dict(meta.get("electrodes") or {}) if ours and meta.get("electrodes") else info["electrodes"],
        unit=str(meta.get("unit") or info.get("read_unit") or "µV") if ours else info.get("read_unit", "µV"),
        channel_units=dict(meta.get("channel_units") or {}) if ours else {},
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
    """Foreign units table -> Clusters (one cluster per unit, numbered within its channel). Spike times are session
    seconds; with the recording `info`, peak_index counts from its start (t0) like spikes cut from it, and the
    recording's length — or up to the last spike, when the units go on after it — is the detection's duration
    (firing rates, presence). Spikes before the start are left out."""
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
    t0 = float(info["t0"]) if info else 0.0
    quality = _values(u["quality"]) if "quality" in u else [None] * len(unit_ids)   # curation label, if any
    early = 0
    spike_channel, peak, labels, metrics, per_ch = [], [], [], [], {}
    for a, b, uid, ch, q in zip(starts, ends, unit_ids, unit_ch, quality):
        k = per_ch.setdefault(ch, 0)
        per_ch[ch] += 1
        pk = np.round((times[a:b] - t0) * fs).astype(np.int64)
        early += int((pk < 0).sum())
        pk = pk[pk >= 0]
        spike_channel += [ch] * len(pk)
        peak.append(pk)
        labels += [k] * len(pk)
        metrics.append({"channel": ch, "label": k, "n": int(len(pk)), "unit_id": uid})
        if q:
            metrics[-1]["group"] = str(q).strip().lower()
    order = np.argsort(np.concatenate(peak), kind="stable") if peak else np.zeros(0, np.int64)
    peak_index = (np.concatenate(peak) if peak else np.zeros(0, np.int64))[order]
    header = _header(f, info, {})
    if not info:
        header["fs_assumed"] = True
    if early:
        warn(f"NWB: {early} spike(s) of the units table are before the recording starts ({t0:g} s) and were left out")
    detection = {}
    if info:
        n = int(info["n"])
        last = int(peak_index.max()) + 1 if len(peak_index) else 0
        if last > n:
            warn(f"NWB: the units table goes on {(last - n) / fs:.3g} s after the end of the recording "
                 f"({n / fs:g} s long)")
        detection["duration_s"] = round(max(n, last) / fs, 6)
    return ClusterData(fs=fs, t0=t0, detection=detection, channels=sorted(per_ch, key=str), header=header,
                       source=source_info(path, "nwb"),
                       waveforms=np.zeros((len(peak_index), 0), np.float32),
                       spike_channel=np.asarray(spike_channel)[order], peak_index=peak_index,
                       labels=np.asarray(labels, np.int64)[order], features=np.zeros((len(peak_index), 0)),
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
            x = _read_signal(f, info, meta, path)
            others = {p: _read_signal(f, i, {}, path, events=x.events.without_channels()[0])
                      for p, i in _other_series(f, info).items()}
            value = {"out": x, **others} if others else x
            has_units = "units" in f and "units/spike_times" in f and f["units/spike_times"].shape[0]
            return share_recording(with_units(value, _read_units(f, info, path)) if has_units else value)
        if "units" in f and "units/spike_times" in f:
            c = _read_units(f, None, path)
            c.recording = from_nwb(f)
            return c
        raise ValueError("NWB file has no ElectricalSeries and no units table.")
