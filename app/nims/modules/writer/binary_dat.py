"""Writer: raw binary .dat + JSON sidecar (Kilosort / SpikeInterface friendly).

rec.dat   samples interleaved in time order (time x channels, C order, little endian), int16 by default
rec.json  sampling_frequency, num_channels, dtype, gain_to_uV, offset_to_uV, t_start, channel ids/names,
          bad channels/intervals, history, recording events — everything the NIMS reader needs to
          restore the signal. Events: "event_times" (absolute s, same clock as t_start, exact
          float64 in JSON) and "event_labels" (text as is), and when they say something "event_durations" (s),
          "event_kinds" and "event_channels" (channel id, null = common); left out when there are none.

Scaling (int16): value_uV = raw * gain_to_uV + offset_to_uV. gain "auto" uses Intan's 0.195 µV/bit
when the signal fits (|x| <= 6.39 mV), else peak/32767 so nothing clips. dtype "float32" is lossless.
SpikeInterface: si.read_binary("rec.dat", sampling_frequency=fs, dtype="int16", num_channels=n,
gain_to_uV=g, offset_to_uV=0). Kilosort: NchanTOT=num_channels, fs=sampling_frequency (a channel
map / probe file is not written).

A signal still in its file (LazyArray) is written part by part, never read whole: the "auto" gain's peak is found
part by part first (the largest value is the same however the signal is cut), so the file is the same.
"""
from __future__ import annotations

import json
import os

import numpy as np

from nims.api import LazyArray, SignalData, to_jsonable, writer
from nims.modlib.internal.io.writer_meta import recording_events

INTAN_GAIN = 0.195  # µV per bit


def sidecar_path(path: str) -> str:
    return os.path.splitext(path)[0] + ".json"


def choose_gain(data) -> float:
    if isinstance(data, LazyArray):   # part by part: the peak of the parts is the peak of the whole
        peaks = [float(np.max(np.abs(data.read(None, a, b)))) for a, b in data.blocks()]
        peak = max(peaks) if peaks else 0.0
    else:
        peak = float(np.max(np.abs(data))) if data.size else 0.0
    if not np.isfinite(peak):
        raise ValueError("Binary .dat: the signal contains NaN/inf.")
    return INTAN_GAIN if peak <= INTAN_GAIN * 32767 else peak / 32767


@writer("Binary .dat", extension="dat", data_types=(SignalData,),
        description="Raw binary int16 + JSON sidecar (.dat, Kilosort/SpikeInterface)",
        options={"dtype": "int16", "gain_to_uV": "auto"}, streams=True)
def write_dat(obj: SignalData, path: str, dtype: str = "int16", gain_to_uV="auto"):
    data = obj.data if isinstance(obj.data, LazyArray) else np.asarray(obj.data)
    dtype = np.dtype(dtype).newbyteorder("<")
    if dtype.kind == "f":
        gain = 1.0
    elif dtype == np.dtype("<i2"):
        gain = choose_gain(data) if gain_to_uV in ("auto", None) else float(gain_to_uV)
    else:
        raise ValueError("Binary .dat: dtype must be int16 or float32.")
    step = max(1, 2 ** 22 // max(1, obj.n_channels))
    with open(path, "wb") as fh:
        for a in range(0, obj.n_samples, step):
            blk = data[:, a:a + step].T
            if dtype.kind == "i":
                blk = np.clip(np.round(blk / gain), -32768, 32767)
            fh.write(np.ascontiguousarray(blk, dtype=dtype).tobytes())
    side = {
        "format": "nims-binary", "version": 1, "file": os.path.basename(path),
        "sampling_frequency": float(obj.fs), "num_channels": obj.n_channels, "num_samples": obj.n_samples,
        "dtype": dtype.name, "time_axis": 0, "gain_to_uV": gain, "offset_to_uV": 0.0, "t_start": float(obj.t0),
        "channel_ids": list(obj.channels), "channel_names": list(obj.channel_names),
        "bad_channels": list(obj.bad_channels), "bad_intervals": [list(iv) for iv in obj.bad_intervals],
        "history": obj.history, "source": obj.source, "header": obj.header,
        "unit": obj.unit, "channel_units": dict(obj.channel_units),
    }
    if obj.electrodes:
        side["electrodes"] = obj.electrodes
    if obj.recording:
        side["recording"] = obj.recording
    ev = recording_events(obj, "Binary .dat")
    side = to_jsonable(side, max_items=100000)
    if ev.n_events:  # plain lists: never shortened by to_jsonable
        side.update(event_times=[float(t) for t in ev.times], event_labels=list(ev.labels))
        if np.any(ev.durations):
            side["event_durations"] = [float(d) for d in ev.durations]
        if any(ev.kind_names):
            side["event_kinds"] = list(ev.kinds)
        if ev.n_channel_events:  # channel id of each event, null = common
            side["event_channels"] = [to_jsonable(c) for c in ev.event_channels]
    with open(sidecar_path(path), "w", encoding="utf-8") as fh:
        json.dump(side, fh, indent=1)
