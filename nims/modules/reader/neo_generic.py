"""Readers: other electrophysiology formats through neo.rawio (Open Ephys, Neuralynx, Plexon, Axon,
Intan RHD, SpikeGLX, Micromed, NeuroExplorer, CED .smrx, Biocam, WinEDR/WinWCP). Needs neo.

The signal stream with the most channels x rate is read (block 0, segment 0), scaled to µV from
the channel units; the other streams / segments are listed in the header. The probe only calls
parse_header() (no samples are read, though some formats scan their file index to build it).
Extensions already handled by a dedicated reader (.rhs, .ns*, .smr, TDT, .dat, .edf ...) are not
claimed here.
"""
from __future__ import annotations

import os

import numpy as np

from nims.framework.core.registry import reader
from nims.framework.datatype import SignalData

from nims.modlib.internal.io.reader_common import source_info
from nims.modlib.internal.io.reader_probe import signal_probe

UNIT_TO_UV = {"v": 1e6, "mv": 1e3, "uv": 1.0, "µv": 1.0, "μv": 1.0, "nv": 1e-3}

# (reader name, rawio class, extensions, folder, description)
FORMATS = [
    ("Open Ephys binary", "OpenEphysBinaryRawIO", ["oebin"], True,
     "Open Ephys binary (structure.oebin; the recording folder is read)"),
    ("Open Ephys legacy", "OpenEphysRawIO", ["continuous"], True, "Open Ephys legacy (.continuous folder)"),
    ("Neuralynx", "NeuralynxRawIO", ["ncs"], True, "Neuralynx (.ncs folder)"),
    ("Plexon", "PlexonRawIO", ["plx"], False, "Plexon (.plx)"),
    ("Axon ABF", "AxonRawIO", ["abf"], False, "Axon Binary Format (.abf)"),
    ("Intan RHD", "IntanRawIO", ["rhd"], False, "Intan recording (.rhd)"),
    ("SpikeGLX", "SpikeGLXRawIO", ["meta"], True, "SpikeGLX (.meta/.bin folder)"),
    ("Micromed", "MicromedRawIO", ["trc"], False, "Micromed (.trc)"),
    ("NeuroExplorer", "NeuroExplorerRawIO", ["nex"], False, "NeuroExplorer (.nex)"),
    ("CED Spike2 64-bit", "CedRawIO", ["smrx"], False, "CED Spike2 64-bit (.smrx; needs sonpy)"),
    ("Biocam", "BiocamRawIO", ["brw"], False, "3Brain Biocam (.brw)"),
    ("WinEDR", "WinEdrRawIO", ["edr"], False, "WinEDR (.edr)"),
    ("WinWCP", "WinWcpRawIO", ["wcp"], False, "WinWCP (.wcp)"),
]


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
        header={"stream": str(streams[si]["name"]), "streams": [str(s["name"]) for s in streams],
                "n_blocks": int(r.block_count()), "n_segments": int(r.segment_count(0)),
                "units": sorted({str(c["units"]) for c in chans}), "rawio": type(r).__name__},
    )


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
    return SignalData(data=data, fs=lay["fs"], t0=lay["t0"], channels=list(range(1, n_ch + 1)),
                      channel_names=lay["names"], header=lay["header"], source=source_info(path, fmt))


def _register(name: str, cls_name: str, exts: list[str], folder: bool, description: str):
    fmt = exts[0]

    def probe(path: str) -> dict:
        return neo_probe(open_rawio(cls_name, path, folder), fmt)

    def read(path: str) -> SignalData:
        target = path if not folder or os.path.isdir(path) else os.path.dirname(path)
        return neo_read(open_rawio(cls_name, path, folder), target, fmt)

    reader(name, extensions=exts, folder=folder, description=description, probe=probe)(read)


for _args in FORMATS:
    _register(*_args)
