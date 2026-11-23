"""Example workspaces (Help ▸ Examples): ready-wired pipelines on a synthetic recording from the Signal generator,
so they need no files. Each opens as a new untitled workspace (Save as… keeps it) with notes saying what to try.

    spikes     Signal generator (spikes + noise + hum) → Frequency filter → Spike Detection → Spike Clustering,
               with a Signal view, a Spike waveform view and a Cluster view
    evoked     Signal generator (stimulus events with an evoked response) → Events (from the recording) →
               Epochs → Epoch average, with an Epochs view and a Signal view of the average
    spectrum   Signal generator (10 Hz alpha + 1/f noise + hum) → Spectral analysis → Spectrum view

The examples are built here from block names and parameters (not stored files), so they follow the blocks as
they change; tests/framework/test_examples.py runs every example and checks what it should show.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable

from . import model as M
from .note import Note
from .serialize import Workspace

X, Y = 260.0, 170.0   # grid of the layout: one column per step


@dataclass
class Example:
    key: str
    title: str
    description: str
    build: Callable[[], Workspace]


def _signals(*items) -> str:
    """The Signal generator's signal list (its hidden "signals" parameter): [(kind, settings)]."""
    return json.dumps([{"id": i + 1, "kind": kind, "on": True, "channels": "all", "settings": settings}
                       for i, (kind, settings) in enumerate(items)])


def _block(g: M.Graph, name: str, col: float, row: float = 0.0, **params) -> M.ProcessorNode:
    node = M.ProcessorNode(name, params or None, pos=(col * X, row * Y))
    if node.spec is None:
        raise ValueError(f"the example needs the block '{name}', which is not loaded")
    return g.add_node(node)


def _note(g: M.Graph, text: str, col: float, row: float, width: float = 300.0, height: float = 120.0):
    g.add_note(Note(text=text, pos=(col * X, row * Y), size=(width, height)))


def spikes() -> Workspace:
    ws = Workspace()
    g = ws.graph
    gen = _block(g, "Signal generator", 0, n_channels=4, fs=30000.0, duration=10.0, seed=1,
                 signals=_signals(("Spikes", {"units": 2, "rate_hz": 8.0, "amplitude_uv": 120.0}),
                                  ("Noise", {"rms_uv": 10.0}),
                                  ("Line noise", {"freq_hz": 60.0, "amplitude_uv": 20.0})))
    filt = _block(g, "Frequency filter", 1, low=300.0, high=3000.0)
    det = _block(g, "Spike Detection", 2)
    clu = _block(g, "Spike Clustering", 3)
    raw = _block(g, "Signal view", 1, 1.3)
    wav = _block(g, "Spike waveform view", 3, 1.3)
    cv = _block(g, "Cluster view", 4, 0)
    g.connect(gen, "out", filt, "in")
    g.connect(filt, "out", det, "in")
    g.connect(det, "spikes", clu, "spikes")
    g.connect(gen, "out", raw, "in")
    g.connect(det, "spikes", wav, "in")
    g.connect(clu, "clusters", cv, "in")
    _note(g, "Spike sorting on a made-up recording: 4 channels, 2 neurons each, noise and 60 Hz hum.\n"
             "1. Double-click Signal view: the raw signal.\n"
             "2. Double-click Spike Detection: drag a channel's threshold line.\n"
             "3. Double-click Spike Clustering: the units it found.", 0, -1.1, 330, 130)
    _note(g, "Change Frequency filter's cut-offs (or the Signal generator's signals) and watch the open "
             "windows follow (Live).", 1.6, 2.4, 300, 80)
    return ws


def evoked() -> Workspace:
    ws = Workspace()
    g = ws.graph
    gen = _block(g, "Signal generator", 0, n_channels=4, fs=1000.0, duration=60.0, seed=2,
                 signals=_signals(("Events", {"label": "stim", "interval_s": 1.0, "first_s": 1.0,
                                              "evoked_uv": 30.0}),
                                  ("Noise", {"color": "Pink (1/f)", "rms_uv": 20.0})))
    ev = _block(g, "Events", 1, 0.9, source="From recording")
    ep = _block(g, "Epochs", 2, before=0.2, after=0.8, baseline="mean before onset")
    avg = _block(g, "Epoch average", 3)
    epv = _block(g, "Epochs view", 3, 1.3)
    sv = _block(g, "Signal view", 4)
    g.connect(gen, "out", ev, "in")
    g.connect(gen, "out", ep, "in")
    g.connect(ev, "out", ep, "events")
    g.connect(ep, "out", avg, "in")
    g.connect(ep, "out", epv, "in")
    g.connect(avg, "out", sv, "in")
    _note(g, "Evoked response: a stimulus every second, hidden in noise.\n"
             "Events takes the stimulus times stored in the recording, Epochs cuts −0.2…0.8 s around each, "
             "Epoch average averages them.\nDouble-click Epochs view (single trials) and Signal view (the "
             "average: a dip at 30 ms, a peak at 80 ms).", 0, -1.2, 360, 140)
    return ws


def spectrum() -> Workspace:
    ws = Workspace()
    g = ws.graph
    gen = _block(g, "Signal generator", 0, n_channels=4, fs=1000.0, duration=30.0, seed=3,
                 signals=_signals(("Waveform", {"shape": "Sine", "freq_hz": 10.0, "amplitude": 20.0}),
                                  ("Noise", {"color": "Pink (1/f)", "rms_uv": 10.0}),
                                  ("Line noise", {"freq_hz": 50.0, "amplitude_uv": 5.0})))
    sa = _block(g, "Spectral analysis", 1)
    spv = _block(g, "Spectrum view", 2)
    g.connect(gen, "out", sa, "in")
    g.connect(sa, "psd", spv, "in")
    _note(g, "Spectrum: a 10 Hz (alpha) rhythm on 1/f noise with 50 Hz hum.\n"
             "Double-click Spectral analysis: the spectrum, the band powers (its 'bands' table) and the "
             "spectrogram tab. Spectrum view shows the PSD on its own.", 0, -1.1, 340, 120)
    return ws


EXAMPLES = [
    Example("spikes", "Spikes: filter → detect → cluster",
            "Band-pass filter a recording with spikes, detect them with a threshold and sort them into units",
            spikes),
    Example("evoked", "Evoked response: events → epochs → average",
            "Cut the recording around stimulus events and average the trials", evoked),
    Example("spectrum", "Spectrum: alpha rhythm and band powers",
            "Power spectrum and band powers of a recording with a 10 Hz rhythm", spectrum),
]


def build(key: str) -> Workspace:
    ex = next((e for e in EXAMPLES if e.key == key), None)
    if ex is None:
        raise KeyError(f"no example '{key}'")
    return ex.build()


__all__ = ["EXAMPLES", "Example", "build"]
