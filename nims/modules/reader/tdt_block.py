"""Reader: TDT tank block (a folder). Uses tdt when installed, else neo (TdtRawIO).

Stream: "rawa" when present (the one the legacy app used), else the largest. Values are volts in
the block and become µV. The probe parses the block index with neo (no samples are read).

Events (with tdt): every epoc store gives the recording's events: kind = the store name (e.g. "PtC1", "Tick"),
label = the value it holds (16, 2064 …), duration = offset - onset (0 when the offset is not known, e.g. the
last one). A block with epocs but no stream gives the events alone (the data block's output is Events).
The block's other stream stores (with tdt; e.g. "LFP1", "ANIN") are more outputs named after the store, in µV,
with the common events.
Sorted units (with tdt): snip stores give a second output "units" (Clusters: one unit per channel and sort
code, with the snippets as waveforms; nims/modlib/internal/io/sorted_units.py).
"""
import os

import numpy as np

from nims.api import EventData, SignalData, reader
from nims.modlib.internal.io.neo_io import neo_events, neo_probe, neo_read
from nims.modlib.internal.io.reader_common import source_info
from nims.modlib.internal.io.reader_probe import signal_probe
from nims.modlib.internal.io.recording_info import from_tdt, share_recording
from nims.modlib.internal.io.sorted_units import Unit, clusters_from_units, probe_with_units, with_units


def _folder(path: str) -> str:
    return path if os.path.isdir(path) else os.path.dirname(path)


def _neo(folder: str):
    from neo.rawio import TdtRawIO
    r = TdtRawIO(dirname=folder)
    r.parse_header()
    return r


def _neo_stream(r) -> int:
    streams = r.header["signal_streams"]
    if len(streams) == 0:
        raise ValueError("The TDT block has no continuous streams.")
    names = [str(s["name"]).lower() for s in streams]
    if "rawa" in names:
        return names.index("rawa")
    sig = r.header["signal_channels"]

    def size(i):
        n_ch = int(np.sum(sig["stream_id"] == streams[i]["id"]))
        return n_ch * int(r.get_signal_size(block_index=0, seg_index=0, stream_index=i))
    return max(range(len(streams)), key=size)


def _label(v) -> str:
    v = float(v)
    return str(int(v)) if v.is_integer() else repr(v)


def epoc_events(blk) -> EventData:
    """The epocs of a tdt block (tdt.read_block result) as events."""
    times, durations, labels, kinds = [], [], [], []
    for name in getattr(blk, "epocs", {}).keys():
        e = blk.epocs[name]
        on = np.atleast_1d(np.asarray(e.onset, np.float64))
        off = np.atleast_1d(np.asarray(getattr(e, "offset", on), np.float64))
        data = np.atleast_1d(np.asarray(getattr(e, "data", np.zeros(len(on)))))
        if off.shape != on.shape:
            off = on
        d = np.where(np.isfinite(off) & (off > on), off - on, 0.0)
        times.append(on)
        durations.append(d)
        labels += [_label(v) for v in data] if len(data) == len(on) else [str(name)] * len(on)
        kinds += [str(name)] * len(on)
    if not times:
        return EventData()
    return EventData(np.concatenate(times), labels=labels, durations=np.concatenate(durations), kinds=kinds)


def snip_units(blk, fs: float | None, source=None, t0: float = 0.0, duration_s: float | None = None):
    """The snips of a tdt block as Clusters (one unit per channel and sort code), or None."""
    units = []
    for name in getattr(blk, "snips", {}).keys():
        s = blk.snips[name]
        ts = np.atleast_1d(np.asarray(s.ts, np.float64))
        chan = np.atleast_1d(np.asarray(s.chan)).astype(np.int64)
        code = np.atleast_1d(np.asarray(getattr(s, "sortcode", np.zeros(len(ts))))).astype(np.int64)
        data = np.asarray(s.data, np.float32)
        wf = data * np.float32(1e6) if data.ndim == 2 and len(data) == len(ts) else None  # V -> µV
        for c, k in sorted({(int(c), int(k)) for c, k in zip(chan, code)}):
            m = (chan == c) & (code == k)
            units.append(Unit(channel=c, unit=k, times=ts[m], waveforms=None if wf is None else wf[m],
                              wf_fs=float(s.fs), metrics={"name": str(name)}))
    return clusters_from_units(units, fs, "TDT snips", source=source, t0=t0, duration_s=duration_s)


def _snip_count(folder: str) -> int:
    from tdt import read_block
    h = read_block(folder, headers=1)
    return sum(len(np.atleast_1d(_field(h.stores[k], "ts", []))) for k in h.stores.keys()
               if _field(h.stores[k], "type_str") == "snips")


def _epocs_only(folder: str) -> EventData:
    from tdt import read_block
    return epoc_events(read_block(folder, evtype=["epocs"]))


DFORM_BYTES = {0: 4, 1: 4, 2: 2, 3: 1, 4: 8}  # TDT data formats: float32, int32, int16, int8, float64
CHUNK_HEADER_WORDS = 10                       # each stored chunk: 10 header words, then the samples


def _field(store, key, default=None):
    """A field of a tdt StructType (its .get is not a dict's)."""
    return store[key] if key in store.keys() else default


def _probe_headers(folder: str) -> dict:
    """Probe from the block's store list (tdt, headers only) when neo cannot parse the block."""
    from tdt import read_block
    h = read_block(folder, headers=1)
    stores = {k: h.stores[k] for k in h.stores.keys()}
    streams = {k: v for k, v in stores.items() if _field(v, "type_str") == "streams"}
    n_ev = sum(len(np.atleast_1d(_field(v, "onset", []))) for v in stores.values() if _field(v, "type_str") == "epocs")
    if not streams:
        ev = _epocs_only(folder)
        return {"kind": "events", "summary": dict(ev.summary(), format="tdt"), "header": {"epocs only": True}}

    def samples(v):
        chans = np.atleast_1d(np.asarray(_field(v, "chan", [])))
        n_ch = max(1, len(np.unique(chans)))
        per_chunk = (int(v["size"]) - CHUNK_HEADER_WORDS) * 4 // DFORM_BYTES.get(int(_field(v, "dform", 0)), 4)
        return n_ch, len(chans) // n_ch * per_chunk
    name = "rawa" if "rawa" in streams else max(streams, key=lambda k: np.prod(samples(streams[k])))
    n_ch, n = samples(streams[name])
    n_snips = sum(len(np.atleast_1d(_field(v, "ts", []))) for v in stores.values() if _field(v, "type_str") == "snips")
    info = signal_probe("tdt", n_ch, n, float(streams[name]["fs"]), {"stream": name, "streams": list(streams)},
                        **({"events": n_ev} if n_ev else {}))
    if len(streams) > 1:
        info["outputs"] = {"out": {"kind": "signal"}, **{k: {"kind": "signal"} for k in streams if k != name}}
    return probe_with_units(info, n_snips)


def probe_tdt(path: str) -> dict:
    folder = _folder(path)
    try:
        r = _neo(folder)
        info = neo_probe(r, "tdt", _neo_stream(r))
    except Exception:  # neo cannot parse every block (e.g. one with epocs only): the store list from tdt
        try:
            return _probe_headers(folder)
        except ImportError:
            raise ValueError("neo cannot read this TDT block; install the tdt package (pip install tdt).") from None
    try:
        n_ev = _epocs_only(folder).n_events
    except Exception:
        n_ev = 0
    if n_ev:
        info["summary"]["events"] = n_ev
    else:
        info["summary"].pop("events", None)
    names = [str(s["name"]) for s in r.header["signal_streams"]]
    main = names[_neo_stream(r)]
    if len(names) > 1:
        info["outputs"] = {"out": {"kind": "signal"}, **{k: {"kind": "signal"} for k in names if k != main}}
    try:
        return probe_with_units(info, _snip_count(folder))
    except Exception:
        return info


@reader("TDT block", extensions=["tsq", "tev", "tbk"], folder=True,
        description="TDT tank block (select any file inside the block folder)", probe=probe_tdt)
def read_tdt(path: str) -> SignalData:
    folder = _folder(path)
    try:
        from tdt import read_block
    except ImportError:
        r = _neo(folder)
        # neo labels TDT streams "uV" but the stored floats are volts (as with the tdt package)
        x = neo_read(r, folder, "tdt", _neo_stream(r), scale=1e6, folder=True)
        return x.derive(x.data, events=neo_events(r))
    blk = read_block(folder)
    streams = blk.streams
    events = epoc_events(blk)
    if not len(streams.keys()):
        if not events.n_events:
            raise ValueError("This TDT block has neither a continuous stream nor epocs.")
        events.source.update(source_info(folder, "tdt"))
        return events
    if "rawa" in streams.keys():  # the stream the legacy app used
        name = "rawa"
    else:  # otherwise the largest stream
        name = max(streams.keys(), key=lambda k: np.asarray(streams[k].data).size)
    st = streams[name]
    data = np.atleast_2d(np.asarray(st.data, dtype=np.float32)) * 1e6  # V -> µV
    x = SignalData(
        data=data, fs=float(st.fs), t0=float(getattr(st, "start_time", 0.0) or 0.0), events=events,
        recording=from_tdt(getattr(blk, "info", {})),
        channels=list(range(1, data.shape[0] + 1)),
        header={"stream": name, "streams": list(streams.keys()), "info": dict(getattr(blk, "info", {}))},
        source=source_info(folder, "tdt"),
    )
    common = events.without_channels()[0]
    others = {}
    for k in streams.keys():
        if k == name or k in ("out", "units"):
            continue
        s = streams[k]
        d = np.atleast_2d(np.asarray(s.data, dtype=np.float32)) * 1e6
        others[str(k)] = SignalData(data=d, fs=float(s.fs), t0=float(getattr(s, "start_time", 0.0) or 0.0),
                                    channels=list(range(1, d.shape[0] + 1)), events=common,
                                    header={"stream": str(k)}, source=source_info(folder, "tdt"))
    return share_recording(with_units({"out": x, **others} if others else x, snip_units(blk, x.fs, source=x.source, t0=x.t0,
                                                                                         duration_s=x.duration)))
