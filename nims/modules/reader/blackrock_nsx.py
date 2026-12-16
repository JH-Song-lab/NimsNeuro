"""Reader: Blackrock NSx (.ns1 – .ns9). Uses MNE (mne.io.read_raw_nsx), else brpylib when MNE cannot read the file.

The probe reads the header through MNE (preload=False), without the samples.

Events: the .nev file of the same name next to it (Blackrock writes one per recording) gives the recording's
events through neo: digital / serial input port words (label = the value read), analog input threshold events,
comments; kind = the port / channel name. Its spikes are a second output "units" (Clusters: one unit per
electrode and unit number, with the waveforms; unit 255 is marked noise). A missing or unreadable .nev only
means no events and no units.

The recording's other NSx files (same name, other rate: .ns2 at 1 kHz next to .ns5 at 30 kHz …) are more outputs
"ns2", "ns5" …, their samples left in their file until a block reads them, with the common events.
"""
import importlib.util
import os
import re

import numpy as np

from nims.api import EventData, SignalData, microvolt_factor, reader
from nims.modlib.internal.io.mne_io import mne_lazy, mne_probe, mne_read
from nims.modlib.internal.io.neo_io import neo_event_count, neo_events
from nims.modlib.internal.io.recording_info import share_recording
from nims.modlib.internal.io.sorted_units import neo_unit_count, neo_units, probe_with_units, with_units

NOISE_UNIT = 255  # Blackrock's unit number for noise
from nims.modlib.internal.io.reader_common import source_info


def _fmt(path: str) -> str:
    return os.path.splitext(path)[1].lstrip(".").lower()


def _nev(path: str):
    """neo's reader of the .nev next to `path` (no NSx loaded), or None."""
    nev = os.path.splitext(path)[0] + ".nev"
    if not os.path.isfile(nev):
        return None
    try:
        from neo.rawio import BlackrockRawIO
        r = BlackrockRawIO(filename=nev, nsx_to_load=[])
        r.parse_header()
        return r
    except Exception:
        return None




def _siblings(path: str) -> list[str]:
    """The recording's other NSx files (same name, other .ns<k>)."""
    stem, own = os.path.splitext(path)
    return [stem + f".ns{k}" for k in range(1, 10) if f".ns{k}" != own.lower() and os.path.isfile(stem + f".ns{k}")]


def probe_nsx(path: str) -> dict:
    info = mne_probe(path, _fmt(path))
    sib = _siblings(path)
    if sib:
        info["outputs"] = {"out": {"kind": "signal"}, **{_fmt(s): {"kind": "signal"} for s in sib}}
    r = _nev(path)
    n_ev = neo_event_count(r, segments=range(r.segment_count(0))) if r is not None else 0
    if n_ev:
        info["summary"]["events"] = info["summary"].get("events", 0) + n_ev
    return probe_with_units(info, neo_unit_count(r, segments=range(r.segment_count(0))) if r is not None else 0)


def _with_nev(x: SignalData, path: str):
    """The signal with the .nev's events, and the .nev's units as a second output."""
    r = _nev(path)
    if r is None:
        return x
    segments = range(r.segment_count(0))
    ev = neo_events(r, segments=segments)
    if ev.n_events:
        x = x.derive(x.data, events=EventData.combine([x.events, ev], source=x.events.source))
    units = neo_units(r, "Blackrock .nev", x.fs, segments=segments, noise_units=(NOISE_UNIT,), source=dict(x.source),
                      t0=x.t0, duration_s=x.duration)
    return with_units(x, units)


def _read_brpylib(path: str) -> SignalData:
    """First data segment only, scaled from ADC counts to the file's analog units (µV for neural channels)."""
    from brpylib import NsxFile
    nsx = NsxFile(path)                     # brpylib 2.x opens the file itself; it takes a path, not a handle
    try:
        cont = nsx.getdata("all")
        basic = dict(nsx.basic_header)
        ext = {int(e["ElectrodeID"]): e for e in nsx.extended_headers}
    finally:
        nsx.close()
    ids = [int(e) for e in cont["elec_ids"]]
    data = np.asarray(cont["data"][0], dtype=np.float32)
    if ext:
        h = [ext[i] for i in ids]
        d0 = np.array([e["MinDigitalValue"] for e in h], np.float64)
        d1 = np.array([e["MaxDigitalValue"] for e in h], np.float64)
        a0 = np.array([e["MinAnalogValue"] for e in h], np.float64)
        a1 = np.array([e["MaxAnalogValue"] for e in h], np.float64)
        gain = (a1 - a0) / np.where(d1 == d0, 1.0, d1 - d0)
        # analog values are in each channel's Units ("uV", "mV" …): voltages to µV like every reader
        units = [str(e.get("Units") or "uV").strip() for e in h]
        to_uv = np.array([microvolt_factor(u) or 1.0 for u in units], np.float64)
        data = (((data - d0[:, None]) * gain[:, None] + a0[:, None]) * to_uv[:, None]).astype(np.float32)
        names = [str(e.get("ElectrodeLabel") or i) for e, i in zip(h, ids)]
        channel_units = {str(i): u for i, u in zip(ids, units) if microvolt_factor(u) is None}
    else:                                   # File Spec 2.1 has no extended headers, so no scaling info
        names = [str(i) for i in ids]
        channel_units = {}
    first = cont["data_headers"][0]["Timestamp"]
    t0 = float(first) / float(basic.get("TimeStampResolution") or cont["samp_per_s"])
    header = {"basic_header": {k: str(v) for k, v in basic.items()},
              "n_segments": len(cont["data"]),
              "data_headers": [{k: (int(v) if isinstance(v, (int, np.integer)) else float(v))
                                for k, v in dh.items() if k in ("Timestamp", "NumDataPoints", "data_time_s")}
                               for dh in cont["data_headers"]]}
    return SignalData(
        data=data, fs=float(cont["samp_per_s"]), t0=t0,
        channels=ids, channel_names=names, channel_units=channel_units,
        header=header, source=source_info(path, _fmt(path)),
    )


@reader("Blackrock NSx", description="Blackrock (.ns1-.ns9)",
        matcher=lambda ext: re.fullmatch(r"ns\d", ext) is not None, probe=probe_nsx)
def read_nsx(path: str):
    try:
        x = mne_read(path, _fmt(path))
        if x.n_samples:   # the samples stay in the file: read both ends now, so a file MNE cannot read falls back
            x.data.read(None, 0, 1)
            x.data.read(None, x.n_samples - 1, x.n_samples)
    except Exception:
        if importlib.util.find_spec("brpylib") is None:
            raise
        x = _read_brpylib(path)
    value = _with_nev(x, path)
    main = value["out"] if isinstance(value, dict) else value
    others = {}
    for s in _siblings(path):
        try:
            others[_fmt(s)] = mne_lazy(s, _fmt(s), events=main.events.without_channels()[0])
        except Exception:  # a sibling MNE cannot read is left out
            continue
    if not others:
        return share_recording(value)
    ports = dict(value) if isinstance(value, dict) else {"out": value}
    units = ports.pop("units", None)
    ports.update(others)
    if units is not None:
        ports["units"] = units
    return share_recording(ports)
