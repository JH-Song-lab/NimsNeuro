"""Readers: other electrophysiology formats through neo.rawio (Open Ephys, Neuralynx, Plexon, Axon,
Intan RHD, SpikeGLX, Micromed, NeuroExplorer, CED .smrx, Biocam, WinEDR/WinWCP). Needs neo.

The signal stream with the most channels x rate is the main output (block 0, segment 0; its samples stay in the
file and are read in parts when it does not fit in memory), scaled to µV from the channel units; the other
streams / segments are listed in the header. The probe only calls parse_header() (no samples are read, though some formats scan their file index to build it).
The file's event / epoch channels (Open Ephys TTL / messages, Neuralynx Events.nev, Plexon events, …) become the
recording's events: kind = the channel's name, label = the event's text (the channel's name when it has none).
The other signal streams (Intan RHD ADC / supply voltage, SpikeGLX nidq / LF, Open Ephys's other sources, …) are
more outputs named after the stream, their samples left in the file until a block reads them (0/1 digital lines
are not: their rising edges are events). They carry the recording's common events too.
Sorted units (Plexon, Neuralynx tetrodes, …) are a second output "units" (Clusters; see
nims/modlib/internal/io/sorted_units.py).
Intan RHD keeps its board digital inputs as 0/1 samples, not as events: each rising edge becomes an event
"DIN<n>" (n = 1..16, DIN-00 = DIN1, as the Intan RHS reader names them; a renamed line keeps its name).
Extensions already handled by a dedicated reader (.rhs, .ns*, .smr, TDT, .dat, .edf ...) are not
claimed here.
"""
from __future__ import annotations

import os

import re

from nims.api import EventData, SignalData, reader
from nims.modlib.internal.io.neo_io import (common_events, digital_edges, neo_probe, neo_read, open_rawio,
                                            stream_ports, stream_probe_ports, with_ports)
from nims.modlib.internal.io.recording_info import from_intan, share_recording
from nims.modlib.internal.io.sorted_units import neo_unit_count, neo_units, probe_with_units, with_units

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


def _din_label(name: str) -> str:
    m = re.fullmatch(r"DIN-?(\d+)", name.strip())
    return f"DIN{int(m.group(1)) + 1}" if m else name


def _intan_din(x: SignalData, r) -> SignalData:
    """Intan RHD: the rising edges of the board digital inputs as events."""
    din = digital_edges(r, "digital input", _din_label)
    if not din.n_events:
        return x
    return x.derive(x.data, events=EventData.combine([x.events, din], source=x.events.source))


def _register(name: str, cls_name: str, exts: list[str], folder: bool, description: str):
    fmt = exts[0]

    def probe(path: str) -> dict:
        r = open_rawio(cls_name, path, folder)
        return probe_with_units(with_ports(neo_probe(r, fmt), stream_probe_ports(r), probe=True), neo_unit_count(r))

    def read(path: str):
        target = path if not folder or os.path.isdir(path) else os.path.dirname(path)
        r = open_rawio(cls_name, path, folder)
        x = neo_read(r, target, fmt, folder=folder)
        if cls_name == "IntanRawIO":
            x = _intan_din(x, r)
            x.recording = dict(x.recording, **from_intan(getattr(r, "_global_info", None) or {}, "Intan RHD"))
        value = with_ports(x, stream_ports(r, target, fmt, cls_name, folder, events=common_events(x)))
        return share_recording(with_units(value, neo_units(r, name, x.fs, source=x.source, header={"rawio": cls_name},
                                                           t0=x.t0, duration_s=x.duration)))

    reader(name, extensions=exts, folder=folder, description=description, probe=probe)(read)


for _args in FORMATS:
    _register(*_args)
