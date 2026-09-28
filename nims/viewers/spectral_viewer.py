"""Viewer block: Spectral Viewer — legacy "Frequency analysis" tab as a live block.

Inputs  "in"   the signal to analyse (legacy "Filtered data")
        "raw?" optional second signal (legacy "Raw data"); when connected the window offers the
               legacy Raw / Filtered choice separately for the PSD and the spectrogram.
Outputs "psd"          SpectrumData of every good channel (or their mean when averaging)
        "spectrogram"  SpectrogramData of the selected channel only (kept cheap)

The window (nims/gui/viewers/spectral_viewer_window.py) shows the PSD in dB, the band power bars
(Delta … High Gamma, Simpson) and the spectrogram image; its controls edit these params, which
recomputes the block live. Both computations respect artifact annotations (bad channels skipped,
bad intervals left out of the PSD, spectrogram frames over bad intervals blank).

Display-only params (frequency range, colour map) and the selected channel do not recompute the
PSD: results are memoised per input object, so only a changed input or PSD setting redoes Welch.
"""
from __future__ import annotations

import threading
import weakref
from dataclasses import dataclass

from nims.core.params import param
from nims.core.registry import viewer
from nims.core.warnings import warn
from nims.data import SignalData, SpectrogramData, SpectrumData
from nims.processing.spectral.psd import compute_psd
from nims.processing.spectral.spectrogram import compute_spectrogram

BLOCK_NAME = "Spectral Viewer"
FILTERED, RAW = "Filtered data", "Raw data"      # legacy comboBox_psd_dataType items
SOURCES = [FILTERED, RAW]
COLORMAPS = ["viridis", "plasma", "inferno", "magma", "turbo", "CET-L17"]


@dataclass
class SpectralViewerParams:
    psd_source: str = param(FILTERED, label="PSD data", choices=SOURCES,
                            help="Filtered = the 'in' port, Raw = the 'raw' port (legacy Raw/Filtered choice)")
    segment: float = param(10.0, label="PSD segment length (s)", min=0.001, decimals=3,
                           help="Welch nperseg = fs × segment (legacy: 10 s)")
    average: bool = param(False, label="Average channels", help="Legacy 'averaging': mean PSD of all good channels")
    spec_source: str = param(FILTERED, label="Spectrogram data", choices=SOURCES)
    window: int = param(256, label="Spectrogram window (pts)", min=8, max=1_000_000)
    overlap: float = param(50.0, label="Spectrogram overlap (%)", min=0.0, max=99.0)
    channel: str = param("", label="Channel", help="Channel id shown (empty = first good channel)")
    f_min: float = param(0.0, label="Min frequency (Hz)", min=0.0, decimals=1, view=True)
    f_max: float = param(2000.0, label="Max frequency (Hz)", min=0.0, decimals=1, help="Legacy freqRange [0, 2000]",
                         view=True)
    colormap: str = param("viridis", label="Colour map", choices=COLORMAPS, view=True)


# --- memo: recompute only when the input object or a relevant setting changes ------------------
class _Memo:
    """Small identity-keyed memo: (input object, key) -> value, holding the input weakly."""

    def __init__(self, size: int = 6):
        self.size = size
        self._items: list[tuple[weakref.ref, tuple, object]] = []
        self._lock = threading.Lock()

    def get(self, obj, key: tuple, make):
        with self._lock:
            self._items = [it for it in self._items if it[0]() is not None]
            for ref, k, value in self._items:
                if ref() is obj and k == key:
                    return value
        value = make()
        with self._lock:
            self._items.append((weakref.ref(obj), key, value))
            del self._items[:-self.size]
        return value


_memo = _Memo()


def pick_source(choice: str, x_in: SignalData, raw: SignalData | None, what: str) -> SignalData:
    if choice == RAW:
        if raw is not None:
            return raw
        warn(f"{what}: 'Raw data' selected but the 'raw' port is not connected — using 'in'")
    return x_in


def channel_row(x: SignalData, channel: str) -> int:
    """Row of the channel whose id reads `channel`; default = first good channel (else row 0)."""
    text = str(channel).strip()
    if text:
        for i, c in enumerate(x.channels):
            if str(c) == text:
                return i
        warn(f"Channel {text} is not in the data — showing the first channel")
    bad = set(x.bad_channels)
    return next((i for i, c in enumerate(x.channels) if c not in bad), 0)


def spectral_psd(x: SignalData, p: SpectralViewerParams) -> SpectrumData:
    return _memo.get(x, ("psd", float(p.segment), bool(p.average)),
                     lambda: compute_psd(x, p.segment, "all", p.average,
                                         {"op": "PSD", "segment": p.segment, "average": p.average}))


def spectral_spectrogram(x: SignalData, p: SpectralViewerParams) -> SpectrogramData:
    row = channel_row(x, p.channel)
    return _memo.get(x, ("spectrogram", row, int(p.window), float(p.overlap)),
                     lambda: compute_spectrogram(x, [row], p.window, p.overlap,
                                                 {"op": "Spectrogram", "window": p.window, "overlap": p.overlap,
                                                  "channels": str(x.channels[row])}))


@viewer(BLOCK_NAME, inputs={"in": SignalData, "raw?": SignalData},
        outputs={"psd": SpectrumData, "spectrogram": SpectrogramData},
        params=SpectralViewerParams, category="Spectral")
def spectral_viewer(p: SpectralViewerParams, **inputs) -> dict:
    """Live PSD + band power + spectrogram (legacy Frequency analysis tab).
    Optional 'raw' input enables the legacy Raw / Filtered data choice."""
    x_in, raw = inputs["in"], inputs.get("raw")
    if x_in.n_channels == 0 or x_in.n_samples == 0:
        raise ValueError("The input has no data")
    return {"psd": spectral_psd(pick_source(p.psd_source, x_in, raw, "PSD"), p),
            "spectrogram": spectral_spectrogram(pick_source(p.spec_source, x_in, raw, "Spectrogram"), p)}
