"""Readers: other electrophysiology formats through neo.rawio (Open Ephys, Neuralynx, Plexon, Axon,
Intan RHD, SpikeGLX, Micromed, NeuroExplorer, CED .smrx, Biocam, WinEDR/WinWCP). Needs neo.

The signal stream with the most channels x rate is read (block 0, segment 0), scaled to µV from
the channel units; the other streams / segments are listed in the header. The probe only calls
parse_header() (no samples are read, though some formats scan their file index to build it).
The file's event / epoch channels (Open Ephys TTL / messages, Neuralynx Events.nev, Plexon events, …) become the
recording's events: kind = the channel's name, label = the event's text (the channel's name when it has none).
Extensions already handled by a dedicated reader (.rhs, .ns*, .smr, TDT, .dat, .edf ...) are not
claimed here.
"""
from __future__ import annotations

import os

from nims.api import SignalData, reader
from nims.modlib.internal.io.neo_io import neo_probe, neo_read, open_rawio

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
