"""Writer: NWB 2 (Neurodata Without Borders, .nwb) — the canonical exchange format. Needs pynwb.

Continuous  -> ElectricalSeries (time x channels, float as stored, conversion=1e-6 so values
               stay µV on disk and read back in volts by any NWB tool). Raw data goes to
               /acquisition, processed data (non-empty history) to processing/ecephys/FilteredEphys.
Channels    -> electrodes table (+ columns channel_id, channel_name, bad_channel); from SignalData.electrodes the
               probe positions (rel_x / rel_y / rel_z, µm), location, group name and impedance (imp, ohms).
Bad intervals -> the standard "invalid_times" intervals table.
Recording info (SignalData.recording) -> session_start_time (when no other start is given), the subject
               (/general/subject; sex as M / F / U / O), session id / experimenter / institution / lab / experiment,
               the device, and the recorder's filters at the head of the ElectricalSeries' "filtering" text.
Recording events (SignalData.events) -> an EventsTable "events" in /events (core NWB 2.9+: timestamp =
               event time in s on the session clock, the same clock as the ElectricalSeries starting_time =
               t0; columns label (UTF-8), and when they say something duration (s), kind and channel (channel
               id as text, empty = a common event)). Exact (float64, labels as they are, also empty ones and
               events outside the data). Nothing is written when there are no events. Read back by the NWB
               reader (and pynwb).
Spikes / Clusters -> the standard units table (spike times, electrode, mean waveform in volts,
               cluster label and quality metrics); one unit per channel (Spikes) or per
               channel x cluster (Clusters, label -1 = unclustered is left out of the table).
The exact NIMS object (per-spike waveforms, features, history, header) is kept in /scratch
(nims_meta JSON + nims_<array>) so the NWB reader restores it losslessly.
A signal still in its file (LazyArray) is written part by part (the data iterator reads each time range when
HDF5 asks for it), never read whole.
"""
from __future__ import annotations

import os
import uuid
import warnings
from datetime import datetime

import numpy as np

from nims.api import ClusterData, LazyArray, SignalData, SpikeData, writer
from nims.modlib.internal.io.writer_meta import (EVENT_META, META_KEY, all_int_ids, channel_text, meta_json,
                                                 recording_events)


NWB_SEX = {"male": "M", "female": "F", "unknown": "U", "m": "M", "f": "F", "u": "U", "o": "O", "other": "O"}


def _when(text):
    """A recording time (ISO 8601 text) as a timezone-aware datetime, or None."""
    if not text:
        return None
    try:
        t = datetime.fromisoformat(str(text))
    except ValueError:
        return None
    return t if t.tzinfo else t.astimezone()


def _session(rec: dict) -> dict:
    """NWBFile keyword arguments from SignalData.recording's session part."""
    s = rec.get("session") or {}
    kw = {"session_id": s.get("id"), "institution": s.get("institution"), "lab": s.get("lab"),
          "experiment_description": s.get("experiment"),
          "experimenter": [s["experimenter"]] if s.get("experimenter") else None}
    return {k: str(v) if isinstance(v, (int, float)) else v for k, v in kw.items() if v}


def _subject(rec: dict):
    """pynwb Subject from SignalData.recording's subject (None when there is none)."""
    s = rec.get("subject") or {}
    if not s:
        return None
    from pynwb.file import Subject
    kw = {"subject_id": s.get("id"), "species": s.get("species"), "age": s.get("age"),
          "genotype": s.get("genotype"), "strain": s.get("strain"), "description": s.get("description"),
          "weight": None if s.get("weight") is None else str(s["weight"]),
          "sex": NWB_SEX.get(str(s.get("sex", "")).strip().lower()) if s.get("sex") else None,
          "date_of_birth": _when(s.get("birthday"))}
    kw = {k: str(v) if k not in ("date_of_birth",) else v for k, v in kw.items() if v is not None and v != ""}
    return Subject(**kw) if kw else None


def _add_electrodes(nwb, obj):
    dev = (getattr(obj, "recording", None) or {}).get("device") or {}
    device = nwb.create_device(name=str(dev.get("name") or "NIMS"),
                               description=str(dev.get("description") or "exported by NIMS"),
                               **({"manufacturer": str(dev["manufacturer"])} if dev.get("manufacturer") else {}))
    group = nwb.create_electrode_group(name="electrodes", description="all channels", location="unknown",
                                       device=device)
    nwb.add_electrode_column(name="channel_id", description="NIMS channel id")
    nwb.add_electrode_column(name="channel_name", description="channel name")
    nwb.add_electrode_column(name="bad_channel", description="channel marked bad in NIMS")
    int_ids = all_int_ids(obj.channels)
    bad = set(obj.bad_channels)
    el = {str(k): v for k, v in (getattr(obj, "electrodes", None) or {}).items()}
    probe = any(e.get("frame") == "probe" and "x" in e for e in el.values())
    has_imp = any("impedance" in e for e in el.values())
    extra_cols = [c for c in ("group_label",) if any("group" in e for e in el.values())]
    for c in extra_cols:
        nwb.add_electrode_column(name=c, description="electrode group (NIMS electrodes 'group')")
    for i, cid in enumerate(obj.channels):
        name = str(obj.channel_names[i]) if i < len(obj.channel_names) else ""
        e = el.get(str(cid), {})
        kw = {}
        if probe:
            kw.update(rel_x=float(e.get("x", np.nan)) if e.get("frame") == "probe" else np.nan,
                      rel_y=float(e.get("y", np.nan)) if e.get("frame") == "probe" else np.nan)
        if has_imp:
            kw["imp"] = float(e.get("impedance", np.nan))
        if extra_cols:
            kw["group_label"] = str(e.get("group", ""))
        nwb.add_electrode(group=group, location=str(e.get("location") or "unknown"),
                          channel_id=int(cid) if int_ids else str(cid), channel_name=name, bad_channel=cid in bad,
                          **kw)


def _signal_iterator(data: np.ndarray):
    """Stream (channels, samples) data to NWB as (samples, channels) without a transposed copy."""
    from hdmf.data_utils import GenericDataChunkIterator

    class _Transposed(GenericDataChunkIterator):
        def __init__(self, x, **kw):
            self._x = x
            super().__init__(**kw)

        def _get_data(self, selection):
            return np.ascontiguousarray(self._x[selection[1], selection[0]].T)

        def _get_maxshape(self):
            return (self._x.shape[1], self._x.shape[0])

        def _get_dtype(self):
            return self._x.dtype

    n_ch, n = data.shape
    rows = int(min(n, max(1, 2 ** 20 // max(1, n_ch * data.dtype.itemsize))))  # ~1 MB time chunks
    return _Transposed(data, chunk_shape=(rows, n_ch), buffer_gb=0.25, display_progress=False)


def _add_signal(nwb, obj: SignalData, compression):
    from hdmf.backends.hdf5.h5_utils import H5DataIO
    from pynwb.ecephys import ElectricalSeries, FilteredEphys
    data = obj.data if isinstance(obj.data, LazyArray) else np.asarray(obj.data)   # parts read when written
    if data.ndim != 2 or data.shape[1] == 0:
        raise ValueError("NWB: the signal is empty.")
    if not np.issubdtype(data.dtype, np.floating):
        data = data.astype(np.float32)
    region = nwb.create_electrode_table_region(region=list(range(obj.n_channels)), description="all channels")
    steps = [str(h.get("op", h)) if isinstance(h, dict) else str(h) for h in obj.history]
    f = (getattr(obj, "recording", None) or {}).get("filters") or {}
    said = [f"{k[:-3]} {v:g} Hz" for k, v in f.items() if k.endswith("_hz") and isinstance(v, (int, float))]
    if said or f.get("description"):
        steps.insert(0, "recorder: " + (", ".join(said) or str(f["description"])))
    es = ElectricalSeries(name="ElectricalSeries", data=H5DataIO(_signal_iterator(data), compression=compression),
                          electrodes=region, starting_time=float(obj.t0), rate=float(obj.fs), conversion=1e-6,
                          filtering="; ".join(steps) or None,
                          description=f"{obj.source.get('name', 'NIMS signal')} (stored in uV, conversion=1e-6)")
    if obj.history:
        mod = nwb.create_processing_module(name="ecephys", description="processed by NIMS")
        with warnings.catch_warnings():  # the region links to nwb.electrodes, which is fine
            warnings.filterwarnings("ignore", message=".*does not share an ancestor.*")
            mod.add(FilteredEphys(electrical_series=es))
    else:
        nwb.add_acquisition(es)


def _add_events(nwb, obj: SignalData):
    """Recording events -> EventsTable "events" in /events (nothing when there are none)."""
    from hdmf.common import VectorData
    from pynwb.event import DurationVectorData, EventsTable, TimestampVectorData

    from nims.modlib.internal.io.nwb_names import NIMS_EVENTS, NIMS_EVENTS_TABLE_DESCRIPTION
    ev = recording_events(obj, "NWB")
    if not ev.n_events:
        return
    cols = [TimestampVectorData(name="timestamp", description="event time (s, session clock)", data=ev.times),
            VectorData(name="label", description="what the event is", data=list(ev.labels))]
    if np.any(ev.durations):
        cols.append(DurationVectorData(name="duration", description="event duration (s, 0 = a point event)",
                                       data=ev.durations))
    if any(ev.kind_names):
        cols.append(VectorData(name="kind", description="where in the source file the event came from",
                               data=list(ev.kinds)))
    if ev.n_channel_events:
        cols.append(VectorData(name="channel", description="channel id of an event of one channel, empty = common",
                               data=[channel_text(c) for c in ev.event_channels]))
    nwb.add_events_table(EventsTable(name=NIMS_EVENTS, description=NIMS_EVENTS_TABLE_DESCRIPTION, columns=cols))


def _unit_groups(obj: SpikeData):
    """[(channel id, cluster label or None, spike mask)] for the units table."""
    groups = []
    labels = obj.labels if isinstance(obj, ClusterData) and len(obj.labels) == obj.n_spikes else None
    for cid in (v.item() for v in np.unique(obj.spike_channel)):
        m = obj.mask(cid)
        if labels is None:
            groups.append((cid, None, m))
        else:
            for k in sorted(int(v) for v in np.unique(labels[m]) if v >= 0):
                groups.append((cid, k, m & (labels == k)))
    return groups


def _add_units(nwb, obj: SpikeData):
    from pynwb.misc import Units
    if not _unit_groups(obj):
        return  # no spikes: an empty units table cannot be typed; the arrays are still in /scratch
    nwb.units = Units(name="units", description="spikes exported by NIMS", electrode_table=nwb.electrodes,
                      waveform_rate=float(obj.fs), waveform_unit="volts", resolution=1.0 / float(obj.fs))
    nwb.add_unit_column(name="channel_id", description="NIMS channel id of the unit")
    clusters = isinstance(obj, ClusterData)
    metric_keys = []
    if clusters:
        nwb.add_unit_column(name="cluster", description="cluster label within the channel")
        metric_keys = sorted({k for m in obj.metrics for k, v in m.items()
                              if k not in ("channel", "label") and isinstance(v, (int, float, np.number))})
        for k in metric_keys:
            nwb.add_unit_column(name=f"metric_{k}", description=f"NIMS quality metric {k}")
        nwb.add_unit_column(name="quality", description="curation label of the unit: good / mua / noise / "
                                                        "unsorted (NIMS Spike Curation)")
    metrics = {(m.get("channel"), m.get("label")): m for m in obj.metrics} if clusters else {}
    int_ids = all_int_ids(obj.channels)
    times = obj.peak_times
    has_wf = obj.waveforms.ndim == 2 and obj.waveforms.shape[1] > 0
    for cid, label, m in _unit_groups(obj):
        kw = dict(spike_times=np.asarray(times[m], float), electrodes=[obj.row_of(cid)],
                  channel_id=int(cid) if int_ids else str(cid))
        if has_wf:
            kw["waveform_mean"] = obj.waveforms[m].mean(axis=0).astype(np.float64) * 1e-6
        if clusters:
            kw["cluster"] = int(label)
            met = metrics.get((cid, label), {})
            for k in metric_keys:
                v = met.get(k)
                kw[f"metric_{k}"] = float(v) if isinstance(v, (int, float, np.number)) else float("nan")
            kw["quality"] = str(met.get("group") or "unsorted")
        nwb.add_unit(**kw)


@writer("NWB", extension="nwb", data_types=(SignalData, SpikeData),
        description="Neurodata Without Borders (.nwb)",
        options={"compression": None, "session_description": "", "session_start_time": None}, streams=True)
def write_nwb(obj, path: str, compression=None, session_description: str = "", session_start_time=None):
    from pynwb import NWBHDF5IO, NWBFile
    rec = getattr(obj, "recording", None) or {}
    start = session_start_time or _when(rec.get("start")) or datetime.now().astimezone()
    name = obj.source.get("name", "") or os.path.splitext(os.path.basename(path))[0]
    described = (rec.get("session") or {}).get("description")
    nwb = NWBFile(session_description=session_description or described or f"NIMS export of {name}",
                  identifier=str(uuid.uuid4()), session_start_time=start,
                  source_script="NIMS", source_script_file_name="nims", subject=_subject(rec), **_session(rec))
    _add_electrodes(nwb, obj)
    for a, b in obj.bad_intervals:
        nwb.add_invalid_time_interval(start_time=float(a), stop_time=float(b))
    if isinstance(obj, SignalData):
        _add_signal(nwb, obj, compression)
        _add_events(nwb, obj)
        extra_arrays = {}
    else:
        _add_units(nwb, obj)
        extra_arrays = obj._arrays()
    # lossless NIMS restore: metadata + the arrays not already stored in standard containers
    nwb.add_scratch(meta_json(obj, drop=EVENT_META, arrays=sorted(extra_arrays)), name=META_KEY,
                    description="NIMS metadata (JSON) to restore the exact data object")
    for key, arr in extra_arrays.items():
        arr = np.asarray(arr)
        nwb.add_scratch(arr if arr.size else np.zeros(arr.shape, arr.dtype), name=f"nims_{key}",
                        description=f"NIMS array {key}")
    with NWBHDF5IO(path, "w") as io:
        io.write(nwb)
