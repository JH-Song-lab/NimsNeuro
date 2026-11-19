"""Readers: formats MNE-Python opens — EDF/EDF+, BDF, GDF, BrainVision (.vhdr), FIF, EEGLAB (.set),
Neuroscan (.cnt). Needs mne.

Voltage channels are converted from V to µV (other units are kept as they are, see header
"units"). t0 = raw.first_time; annotations starting with "BAD" become bad intervals, every other
annotation becomes a recording event (SignalData.event_times / event_labels, label = the annotation
text; the Events block's "From recording" source turns them into events), info["bads"] become bad
channels. FIF files written by NIMS also restore channel ids, history and the exact events (float64
times, original labels, events outside the recording) from the JSON in info["description"] while the
annotations still match it; "&#NNNN;" escapes MNE writes for non-Latin-1 FIF annotation text are
decoded. EDF+ annotation text is read as UTF-8 (the EDF+ standard). The probe
opens the file with preload=False (header only); EDF/BDF headers are parsed directly because MNE
scans all data records for EDF+ annotations when opening.
"""
from __future__ import annotations

from nims.framework.core.registry import reader
from nims.modlib.internal.io.mne_io import mne_probe, mne_read

FORMATS = [  # (reader name, extensions, description)
    ("EDF", ["edf"], "European Data Format EDF/EDF+ (.edf)"),
    ("BDF", ["bdf"], "BioSemi BDF (.bdf)"),
    ("GDF", ["gdf"], "General Data Format (.gdf)"),
    ("BrainVision", ["vhdr"], "BrainVision (.vhdr + .eeg + .vmrk)"),
    ("MNE FIF", ["fif"], "MNE-Python / Neuromag FIF (.fif)"),
    ("EEGLAB", ["set"], "EEGLAB dataset (.set)"),
    ("Neuroscan CNT", ["cnt"], "Neuroscan continuous (.cnt)"),
]


for _name, _exts, _desc in FORMATS:
    reader(_name, extensions=_exts, description=_desc, probe=mne_probe)(mne_read)
