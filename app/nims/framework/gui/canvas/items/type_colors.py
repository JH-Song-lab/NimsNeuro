"""Colours of the data types on the canvas: ports and links show what flows through them.

Each data type has a colour and a one-line description (shown when a link is double-clicked). A type that
is not listed takes the colour of its nearest listed parent (e.g. a plugin's variant of clusters);
a type of its own from a plugin gets a steady colour made from its name. "Any data" (DataObject, e.g. the
Python block's output) is grey until the block has run and its actual type is known (Node.out_types,
recorded by the engine).
"""
from __future__ import annotations

import zlib

from PySide6.QtGui import QColor

from nims.framework.datatype import (ChannelData, ClusterData, DataObject, EpochedData, EpochTfrData, EventData, SignalData,
                       SpectrogramData, SpectrumData, SpikeData, TableData)

ANY = QColor("#78909c")
# type -> (colour, what it is, in plain words)
TYPES = {
    SignalData: ("#1e88e5", "Continuous signal: channels × samples over time (a recording, filtered, …)"),
    EpochedData: ("#00897b", "Epochs: the signal cut around events (trials × channels × time)"),
    EventData: ("#fb8c00", "Events: time points with labels (stimuli, triggers, marks)"),
    SpikeData: ("#e53935", "Spikes: the time, channel and waveform of every detected spike"),
    ClusterData: ("#ad1457", "Clusters: spikes sorted into units, with quality metrics and curation labels"),
    SpectrumData: ("#43a047", "Spectrum (PSD): power per frequency for each channel"),
    SpectrogramData: ("#7cb342", "Spectrogram: power per frequency over time"),
    EpochTfrData: ("#827717", "Epoch time-frequency: ERSP / ITC around events"),
    TableData: ("#6d4c41", "Table: rows and columns of results (for statistics, CSV / Excel)"),
}
GENERIC = (DataObject, ChannelData)
ANY_TEXT = "Any data: the actual type is known once the block has run"


def _known(t):
    """The nearest listed type of t (itself or a parent); None for a type of its own."""
    for cls in getattr(t, "__mro__", ()):
        if cls in TYPES:
            return cls
        if cls in GENERIC:
            return None
    return None


def type_color(t) -> QColor:
    if t is None or t in GENERIC:
        return QColor(ANY)
    k = _known(t)
    if k is not None:
        return QColor(TYPES[k][0])
    return QColor.fromHsv(zlib.crc32(t.__name__.encode()) % 360, 150, 190)   # a plugin type: steady, its own


def type_name(t) -> str:
    """'Clusters', 'Continuous', … ('Any data' for the generic types)."""
    if t is None or t in GENERIC:
        return "Any data"
    return str(getattr(t, "label", "") or t.__name__)


def type_text(t) -> str:
    """What the type is, in plain words."""
    if t is None or t in GENERIC:
        return ANY_TEXT
    k = _known(t)
    if k is t or (k is not None and t.__doc__ is None):
        return TYPES[k][1]
    if k is not None:
        return f"{TYPES[k][1]} ({type_name(t)})"
    return ""
