"""Reading through neo.rawio: shared by the neo reader module (Open Ephys, Neuralynx, Plexon, ...), the Spike2,
Blackrock and TDT readers. The signal stream with the most channels x rate is read (block 0, segment 0), scaled to
µV from the channel units; the other streams / segments are listed in the header. The file's event / epoch
channels become the recording's events (neo_events: kind = channel name, label = the event's text). The other
signal streams (stream_ports) are more outputs of the data block, their samples left in the file until used."""
from __future__ import annotations

import os
import re
from functools import partial

import numpy as np

from nims.api import EventData, FileArray, SignalData, open_file
from nims.modlib.internal.io.reader_common import electrodes_from, source_info
from nims.modlib.internal.io.recording_info import from_neo
from nims.modlib.internal.io.reader_probe import signal_probe

from nims.api import TO_MICROVOLT as UNIT_TO_UV  # noqa: E402  (v / volts / mV / µV …: their value in µV)



def open_rawio(cls_name: str, path: str, folder: bool):
    import neo.rawio
    cls = getattr(neo.rawio, cls_name)
    target = path if not folder or os.path.isdir(path) else os.path.dirname(path)
    r = cls(dirname=target) if folder else cls(filename=target)
    r.parse_header()
    return r


def pick_stream(r) -> int:
    """Index of the stream with the most channels x sampling rate."""
    streams = r.header["signal_streams"]
    if len(streams) == 0:
        raise ValueError("The file has no continuous signal streams.")
    sig = r.header["signal_channels"]

    def weight(i):
        chans = sig[sig["stream_id"] == streams[i]["id"]]
        return len(chans) * (float(chans["sampling_rate"][0]) if len(chans) else 0.0)
    return max(range(len(streams)), key=weight)


def _stream_layout(r, si: int) -> dict:
    streams = r.header["signal_streams"]
    sig = r.header["signal_channels"]
    chans = sig[sig["stream_id"] == streams[si]["id"]]
    return dict(
        n=int(r.get_signal_size(block_index=0, seg_index=0, stream_index=si)),
        fs=float(r.get_signal_sampling_rate(stream_index=si)),
        t0=float(r.get_signal_t_start(block_index=0, seg_index=0, stream_index=si)),
        names=[str(c["name"]) for c in chans],
        units=[str(c["units"]) for c in chans],
        annotations=_channel_annotations(r, si),
        header={"stream": str(streams[si]["name"]), "streams": [str(s["name"]) for s in streams],
                "n_blocks": int(r.block_count()), "n_segments": int(r.segment_count(0)),
                "units": sorted({str(c["units"]) for c in chans}), "rawio": type(r).__name__},
    )


def _channel_annotations(r, si: int) -> dict:
    """Per-channel annotations neo gives for a stream (e.g. Intan electrode_impedance_magnitude); {} when none."""
    try:
        sig = r.raw_annotations["blocks"][0]["segments"][0]["signals"][si]
        return dict(sig.get("__array_annotations__") or {})
    except Exception:
        return {}


def electrodes_of(lay: dict, ids: list) -> dict:
    """SignalData.electrodes from a stream's units (µV once scaled) and neo's per-channel annotations."""
    ann = lay.get("annotations") or {}
    units = ["uV" if u.strip().lower() in UNIT_TO_UV else u for u in lay["units"]]
    return electrodes_from(ids, unit=units, impedance=ann.get("electrode_impedance_magnitude"),
                           impedance_phase=ann.get("electrode_impedance_phase"))


def unit_scale(units: list[str]) -> np.ndarray:
    return np.array([UNIT_TO_UV.get(u.strip().lower(), 1.0) for u in units], np.float32)


MAX_EVENTS = 1_000_000
KEYBOARD = "keyboard"  # Spike2's keyboard channel: labels are character codes


def _event_kinds(r) -> list[str]:
    """One kind per neo event channel: its name, with its id when two channels share a name."""
    ev = r.header["event_channels"]
    names = [str(e["name"]).strip() or f"events {e['id']}" for e in ev]
    return [f"{n} ({e['id']})" if names.count(n) > 1 and str(e["id"]) else n for n, e in zip(names, ev)]


def _label_text(v, kind: str) -> str:
    s = (v.decode("utf-8", "replace") if isinstance(v, bytes) else str(v)).strip().rstrip("\x00")
    if kind.lower() == KEYBOARD and s.isdigit() and 32 <= int(s) < 127:
        return chr(int(s))  # Spike2 stores a key press as its character code
    return s


def neo_event_count(r, segments=(0,)) -> int:
    """How many events the file's event channels hold (cheap: no event is read)."""
    try:
        n_ch = len(r.header["event_channels"])
        return int(sum(r.event_count(block_index=0, seg_index=s, event_channel_index=i)
                       for s in segments for i in range(n_ch)))
    except Exception:
        return 0


def neo_events(r, segments=(0,)) -> EventData:
    """The events of neo's event / epoch channels (block 0, `segments`): kind = the channel's name, label = the
    event's text (the channel's name when it has none), epochs keep their duration. Common events (neo does not
    tie events to channels). Never raises: unreadable channels are skipped."""
    try:
        kinds = _event_kinds(r)
    except Exception:
        return EventData()
    times, durations, labels, kind_of = [], [], [], []
    total = 0
    for s in segments:
        for i, kind in enumerate(kinds):
            try:
                if not r.event_count(block_index=0, seg_index=s, event_channel_index=i):
                    continue
                ts, dur, lab = r.get_event_timestamps(block_index=0, seg_index=s, event_channel_index=i)
                t = np.asarray(r.rescale_event_timestamp(ts, dtype="float64", event_channel_index=i), np.float64)
                d = (np.zeros(len(t)) if dur is None else
                     np.asarray(r.rescale_epoch_duration(dur, dtype="float64", event_channel_index=i), np.float64))
            except Exception:
                continue
            texts = [_label_text(v, kind) for v in (lab if lab is not None else [""] * len(t))]
            times.append(t)
            durations.append(d if len(d) == len(t) else np.zeros(len(t)))
            labels += [x or kind for x in texts]
            kind_of += [kind] * len(t)
            total += len(t)
            if total >= MAX_EVENTS:
                break
    if not times:
        return EventData()
    return EventData(np.concatenate(times)[:MAX_EVENTS], labels=labels[:MAX_EVENTS],
                     durations=np.concatenate(durations)[:MAX_EVENTS], kinds=kind_of[:MAX_EVENTS])


def digital_edges(r, stream_word: str, label_of) -> EventData:
    """Rising edges (0 -> non-zero) of the channels of the signal stream whose name contains `stream_word` (e.g.
    Intan's "digital input" lines, stored as 0/1 samples, not as events): one event per edge (a line already
    high at the first sample counts), label = label_of(channel name). Read in parts; never raises."""
    try:
        streams = r.header["signal_streams"]
        si = next(i for i, s in enumerate(streams) if stream_word in str(s["name"]).lower())
        sig = r.header["signal_channels"]
        names = [str(c["name"]) for c in sig[sig["stream_id"] == streams[si]["id"]]]
        n = int(r.get_signal_size(block_index=0, seg_index=0, stream_index=si))
        fs = float(r.get_signal_sampling_rate(stream_index=si))
        t0 = float(r.get_signal_t_start(block_index=0, seg_index=0, stream_index=si))
    except (StopIteration, Exception):
        return EventData()
    times, labels = [], []
    prev = np.zeros(len(names), bool)
    step = max(1, 2 ** 22 // max(1, len(names)))
    try:
        for a in range(0, n, step):
            high = np.asarray(r.get_analogsignal_chunk(block_index=0, seg_index=0, i_start=a, i_stop=min(n, a + step),
                                                       stream_index=si)) != 0
            if high.ndim == 1:
                high = high[:, None]
            rise = high & ~np.vstack([prev[None, :], high[:-1]])
            for c in range(high.shape[1]):
                k = np.flatnonzero(rise[:, c])
                if len(k):
                    times.append(t0 + (a + k) / fs)
                    labels += [label_of(names[c])] * len(k)
            prev = high[-1]
    except Exception:
        return EventData()
    if not times:
        return EventData()
    return EventData(np.concatenate(times), labels=labels)


# --- the other signal streams (left in the file) ------------------------------------------------------------
SKIP_STREAM_WORDS = ("digital",)  # 0/1 lines (Intan digital in / out): their edges are events, not a signal


def _open_for(cls_name: str, folder: bool, path: str):
    return open_rawio(cls_name, path, folder)


def stream_read_part(path: str, rows, start: int, stop: int, cls_name: str, folder: bool, stream_index: int,
                     scale) -> np.ndarray:
    """Samples start..stop of one neo stream (block 0, segment 0) in µV, (channels, samples) float32."""
    r = open_file(path, partial(_open_for, cls_name, folder))
    idx = None if rows is None else np.asarray(rows, int)
    raw = r.get_analogsignal_chunk(block_index=0, seg_index=0, i_start=start, i_stop=stop, stream_index=stream_index,
                                   channel_indexes=idx)
    blk = r.rescale_signal_raw_to_float(raw, dtype="float32", stream_index=stream_index, channel_indexes=idx)
    k = np.asarray(scale, np.float32) if idx is None else np.asarray(scale, np.float32)[idx]
    return np.ascontiguousarray(blk.T * k[:, None], dtype=np.float32)


def port_name(stream: str, taken) -> str:
    """A short port name for a stream ("USB board ADC input channel" -> "USB board ADC input"), not yet taken."""
    base = re.sub(r"\s+channels?$", "", str(stream).strip()) or "stream"
    name, k = base, 2
    while name in taken:
        name, k = f"{base} {k}", k + 1
    return name


def other_streams(r) -> list[int]:
    """Indices of the signal streams besides the main one (pick_stream), without 0/1 digital lines."""
    try:
        main = pick_stream(r)
        streams = r.header["signal_streams"]
    except Exception:
        return []
    return [i for i in range(len(streams)) if i != main
            and not any(w in str(streams[i]["name"]).lower() for w in SKIP_STREAM_WORDS)]


def common_events(x) -> EventData:
    """The events another signal group of the same recording gets: the common ones (its channel numbers are not
    the main signal's, so events of one channel would point at the wrong channel)."""
    return x.events.without_channels()[0]


def stream_ports(r, path: str, fmt: str, cls_name: str, folder: bool, taken=("out", "units"), events=None) -> dict:
    """{port: SignalData} of the other streams, their samples left in the file (FileArray, read when used).
    `events`: what they carry (the main signal's common events)."""
    out, names = {}, set(taken)
    for si in other_streams(r):
        try:
            lay = _stream_layout(r, si)
        except Exception:
            continue
        n_ch = len(lay["names"])
        if not n_ch or not lay["n"]:
            continue
        port = port_name(r.header["signal_streams"][si]["name"], names)
        names.add(port)
        data = FileArray(path, stream_read_part, shape=(n_ch, lay["n"]),
                         args={"cls_name": cls_name, "folder": folder, "stream_index": si,
                               "scale": unit_scale(lay["units"])})
        ids = list(range(1, n_ch + 1))
        out[port] = SignalData(data=data, fs=lay["fs"], t0=lay["t0"], channels=ids, channel_names=lay["names"],
                               header=dict(lay["header"], stream=port), source=source_info(path, fmt),
                               electrodes=electrodes_of(lay, ids), events=events if events is not None else EventData())
    return out


def stream_probe_ports(r) -> dict:
    """The probe's {port: {"kind": "signal"}} of the other streams (header only)."""
    names, out = {"out", "units"}, {}
    for si in other_streams(r):
        port = port_name(r.header["signal_streams"][si]["name"], names)
        names.add(port)
        out[port] = {"kind": "signal"}
    return out


def with_ports(info_or_value, extra: dict, probe: bool = False):
    """A reader's result (or probe) with more outputs after "out" (unchanged when `extra` is empty)."""
    if not extra:
        return info_or_value
    if probe:
        outs = dict(info_or_value.get("outputs") or {"out": {"kind": info_or_value.get("kind", "signal")}})
        outs.update(extra)
        return dict(info_or_value, outputs=outs)
    ports = dict(info_or_value) if isinstance(info_or_value, dict) else {"out": info_or_value}
    ports.update(extra)
    return ports


def neo_probe(r, fmt: str, stream_index: int | None = None) -> dict:
    si = pick_stream(r) if stream_index is None else stream_index
    lay = _stream_layout(r, si)
    n_ev = neo_event_count(r)
    return signal_probe(fmt, len(lay["names"]), lay["n"], lay["fs"], lay["header"],
                        **({"events": n_ev} if n_ev else {}))


def neo_read(r, path: str, fmt: str, stream_index: int | None = None, scale=None,
             folder: bool = False) -> SignalData:
    """One stream (block 0, segment 0), its samples left in the file (FileArray: read in parts when used; the
    reader registry reads it at once when it fits in memory). `scale` overrides the per-channel µV factor.
    `path` / `folder`: how a worker process opens the file again (open_rawio)."""
    si = pick_stream(r) if stream_index is None else stream_index
    lay = _stream_layout(r, si)
    n, n_ch = lay["n"], len(lay["names"])
    k = unit_scale(lay["units"]) if scale is None else np.full(n_ch, scale, np.float32)
    data = FileArray(path, stream_read_part, shape=(n_ch, n),
                     args={"cls_name": type(r).__name__, "folder": folder, "stream_index": si, "scale": k})
    ids = list(range(1, n_ch + 1))
    return SignalData(data=data, fs=lay["fs"], t0=lay["t0"], channels=ids, channel_names=lay["names"],
                      header=lay["header"], source=source_info(path, fmt), electrodes=electrodes_of(lay, ids),
                      events=neo_events(r), recording=from_neo(r))
