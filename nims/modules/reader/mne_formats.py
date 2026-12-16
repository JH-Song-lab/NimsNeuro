"""Readers: formats MNE-Python opens — EDF/EDF+, BDF, GDF, BrainVision (.vhdr), FIF, EEGLAB (.set),
Neuroscan (.cnt). Needs mne.

Voltage channels are converted from V to µV (other units are kept as they are, see header
"units"). t0 = raw.first_time; annotations starting with "BAD" become bad intervals, every other
annotation becomes a recording event (SignalData.events: label = the annotation text, its duration, its channel
when the annotation names one (MNE ch_names); BrainVision "<type>/<description>" markers give kind = the marker
type, label = the description, and 1-point markers are point events), info["bads"] become bad channels. Stim
(trigger) channels, e.g. BDF "Status" or FIF "STI 014", give one event per step to a non-zero value (label = the
value, kind = the channel name; read when the file is loaded, not counted by the probe). FIF files written by NIMS also restore channel ids, history and the exact events (float64
times, original labels, events outside the recording) from the JSON in info["description"] while the
annotations still match it; "&#NNNN;" escapes MNE writes for non-Latin-1 FIF annotation text are
decoded. EDF+ annotation text is read as UTF-8 (the EDF+ standard). The probe
opens the file with preload=False (header only); EDF/BDF headers are parsed directly because MNE
scans all data records for EDF+ annotations when opening.
"""
from __future__ import annotations

from nims.api import reader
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
