"""Viewer block: Spike Detection — the first step of spike sorting (detection → clustering → curation).

Detects threshold crossings on every channel. Each channel may have its own threshold (fixed µV or a
multiple of its noise σ); the others use the threshold for all channels (nims/modlib/internal/spike/spike_settings.py).
The default is −4.5 × each channel's noise σ (MAD), so the first run already fits every channel's noise.
Changing one channel recomputes that channel only (nims/modlib/internal/spike/spike_compute.py).

The window (nims/modules/processor/spike/spike_detection_window.py) shows all channels stacked, or only the chosen
ones, each with its own draggable threshold lines and spike boxes, and a waveform preview of the
current channel. Which channels are shown is a view setting: it never changes the result.

Saved spikes connected to "sorting" are shown as saved (thresholds loaded into the block); the recording
on "in" is needed only to edit channels. Output: "spikes" (SpikeData) for the clustering block or a Save block.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, fields

from nims.api import SignalData, SpikeData, param, processor, warn_not_microvolt
from nims.modlib.internal.spike.detect import ALIGNS, AS_DETECTED
from nims.modlib.internal.spike.spike_compute import detect_only, detection_memory
from nims.modlib.internal.spike.spike_settings import MAD, METHODS, UV, settings_from_sorting, sorting_signature
from nims.modlib.internal.spike.threshold import BOTH, HIGH, LOW

BLOCK_NAME = "Spike Detection"
ALL_VIEW, SELECTED_VIEW = "all", "selected"


@dataclass
class SpikeDetectionParams:
    op_name = BLOCK_NAME   # history step name (class attribute, not a parameter)

    method: str = param(MAD, label="Threshold unit", choices=METHODS,
                        help="µV: fixed value. MAD: multiple of each channel's noise σ = median(|x|) / 0.6745, "
                             "so every channel gets a threshold that fits its own noise level")
    mode: str = param(LOW, label="Threshold", choices=[LOW, HIGH, BOTH],
                      help="Low: negative spikes, High: positive, Both: either direction")
    high: float = param(50.0, label="High threshold (µV)", min=-1e9,
                        show=lambda p: p.method == UV and p.mode != LOW)
    low: float = param(-50.0, label="Low threshold (µV)", min=-1e9,
                       show=lambda p: p.method == UV and p.mode != HIGH)
    high_sd: float = param(4.5, label="High threshold (× σ)", min=-1e3, max=1e3, step=0.5,
                           show=lambda p: p.method == MAD and p.mode != LOW)
    low_sd: float = param(-4.5, label="Low threshold (× σ)", min=-1e3, max=1e3, step=0.5,
                          show=lambda p: p.method == MAD and p.mode != HIGH)
    merge_ms: float = param(3.0, label="Merge window (ms)", min=0.0, help="Used in Both mode",
                            show=lambda p: p.mode == BOTH)
    pre_ms: float = param(2.0, label="Pre interval (ms)", min=0.0)
    post_ms: float = param(2.0, label="Post interval (ms)", min=0.0)
    align: str = param(AS_DETECTED, label="Align spikes on", choices=ALIGNS,
                       help="With both thresholds a spike is marked on its larger deflection, so some sit on "
                            "their trough and others on their peak. Negative / Positive peak puts every spike "
                            "on that phase (searched nearby), so the averages and the clustering line them up")
    align_ms: float = param(1.0, label="Align within ± (ms)", min=0.05, max=10.0, step=0.1,
                            show=lambda p: p.align != AS_DETECTED)
    # per-channel thresholds, edited in the window: {"3": {"method", "mode", "high", "low", ...}}
    thresholds: dict = param({}, label="Own thresholds", hidden=True)
    sorting_id: str = param("", label="Loaded spikes", hidden=True)
    # view settings (never change the result)
    channel: str = param("", label="Current channel", view=True, hidden=True)
    view: str = param(ALL_VIEW, label="Show", view=True, hidden=True)
    view_channels: list = param([], label="Shown channels", view=True, hidden=True)


def from_sorting(p: SpikeDetectionParams, s: SpikeData) -> dict:
    """Parameter changes that show saved spikes `s` as they were saved (detection settings only)."""
    names = {f.name for f in fields(SpikeDetectionParams)}
    return {k: v for k, v in settings_from_sorting(p, s).items() if k in names}


@processor(BLOCK_NAME, inputs={"in?": SignalData, "sorting?": SpikeData}, outputs={"spikes": SpikeData},
           params=SpikeDetectionParams, window=BLOCK_NAME, stream="reduce",
           memory=lambda p, inputs: detection_memory(inputs.get("in")))
def spike_detection(p: SpikeDetectionParams, **inputs) -> dict:
    """Spike sorting step 1: threshold detection on every channel, each channel with its own draggable
    threshold if you like. Connect saved spikes to "sorting" to see them again as saved."""
    x: SignalData | None = inputs.get("in")
    s: SpikeData | None = inputs.get("sorting")
    if x is not None and p.method == UV:
        warn_not_microvolt(x, BLOCK_NAME, "the thresholds")
    if s is not None and p.sorting_id != sorting_signature(s):
        p = dataclasses.replace(p, **from_sorting(p, s))   # the window stores these in the block
    return {"spikes": detect_only(p, x, s)}
