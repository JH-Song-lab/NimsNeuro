"""Reading through neo.rawio: shared by the neo reader module (Open Ephys, Neuralynx, Plexon, ...) and the TDT
reader. The signal stream with the most channels x rate is read (block 0, segment 0), scaled to µV from the
channel units; the other streams / segments are listed in the header."""
from __future__ import annotations

import os

import numpy as np

from nims.api import SignalData
from nims.modlib.internal.io.reader_common import electrodes_from, source_info
from nims.modlib.internal.io.reader_probe import signal_probe

UNIT_TO_UV = {"v": 1e6, "mv": 1e3, "uv": 1.0, "µv": 1.0, "μv": 1.0, "nv": 1e-3}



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


def neo_probe(r, fmt: str, stream_index: int | None = None) -> dict:
    si = pick_stream(r) if stream_index is None else stream_index
    lay = _stream_layout(r, si)
    return signal_probe(fmt, len(lay["names"]), lay["n"], lay["fs"], lay["header"])


def neo_read(r, path: str, fmt: str, stream_index: int | None = None, scale=None) -> SignalData:
    """Read one stream (block 0, segment 0) in chunks. `scale` overrides the per-channel µV factor."""
    si = pick_stream(r) if stream_index is None else stream_index
    lay = _stream_layout(r, si)
    n, n_ch = lay["n"], len(lay["names"])
    k = unit_scale(lay["units"]) if scale is None else np.broadcast_to(np.float32(scale), (n_ch,))
    data = np.empty((n_ch, n), np.float32)
    step = max(1, 2 ** 23 // max(1, n_ch))
    for a in range(0, n, step):
        b = min(n, a + step)
        raw = r.get_analogsignal_chunk(block_index=0, seg_index=0, i_start=a, i_stop=b, stream_index=si)
        blk = r.rescale_signal_raw_to_float(raw, dtype="float32", stream_index=si)
        data[:, a:b] = blk.T * k[:, None]
    ids = list(range(1, n_ch + 1))
    return SignalData(data=data, fs=lay["fs"], t0=lay["t0"], channels=ids, channel_names=lay["names"],
                      header=lay["header"], source=source_info(path, fmt), electrodes=electrodes_of(lay, ids))
