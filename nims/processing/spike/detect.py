"""Block: threshold spike detection on every selected channel. Legacy UItest.runSpikeDetection.

Artifact annotations are respected: channels in x.bad_channels are skipped and peaks inside
x.bad_intervals are dropped (without annotations the result is exactly the legacy one).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nims.core.channels import select_rows
from nims.core.params import param, to_dict
from nims.core.registry import processor
from nims.data import SignalData, SpikeData
from nims.data.annotations import in_bad_intervals

from .threshold import BOTH, HIGH, LOW, detect_peaks, merge_ticks


@dataclass
class SpikeDetectParams:
    mode: str = param(LOW, label="Threshold", choices=[LOW, HIGH, BOTH],
                      help="Low: negative spikes, High: positive, Both: either direction")
    high: float = param(50.0, label="High threshold (µV)", min=-1e9)
    low: float = param(-50.0, label="Low threshold (µV)", min=-1e9)
    merge_ms: float = param(3.0, label="Merge window (ms)", min=0.0, help="Used in Both mode")
    pre_ms: float = param(2.0, label="Pre interval (ms)", min=0.0)
    post_ms: float = param(2.0, label="Post interval (ms)", min=0.0)
    channels: str = param("all", label="Channels")


def detect_spikes(x: SignalData, p: SpikeDetectParams, rows: list[int] | None = None,
                  op: str = "Spike Detect") -> SpikeData:
    """Detect spikes on the given data rows (default: p.channels), skipping annotated artifacts."""
    if rows is None:
        rows = select_rows(x.channels, p.channels)
    if x.bad_channels:
        bad = set(x.bad_channels)
        rows = [r for r in rows if x.channels[r] not in bad]
    pre = round(p.pre_ms / 1000 * x.fs)
    post = round(p.post_ms / 1000 * x.fs)
    if pre + post <= 0:
        raise ValueError("Pre + post interval must be > 0.")
    merge = merge_ticks(p.mode, pre, post, p.merge_ms / 1000, x.fs)
    t0 = getattr(x, "t0", 0.0)

    waves, chans, peaks = [], [], []
    offsets = np.arange(-pre, post)
    for r in rows:
        d = x.data[r]
        pk = detect_peaks(d, p.mode, p.high, p.low, pre, post, merge)
        if len(pk) and x.bad_intervals:
            pk = pk[~in_bad_intervals(x, t0 + pk / x.fs)]
        if len(pk):
            waves.append(d[pk[:, None] + offsets[None, :]])
            chans.append(np.full(len(pk), x.channels[r]))
            peaks.append(pk)
    width = pre + post
    return SpikeData(
        waveforms=np.concatenate(waves).astype(np.float32) if waves else np.zeros((0, width), np.float32),
        spike_channel=np.concatenate(chans) if chans else np.zeros(0, np.int64),
        peak_index=np.concatenate(peaks) if peaks else np.zeros(0, np.int64),
        pre=pre, post=post, t0=t0, detection=to_dict(p),
        **dict(x.inherit(), history=list(x.history) + [{"op": op, **to_dict(p)}]),
    )


@processor("Spike Detect", inputs={"in": SignalData}, outputs={"out": SpikeData},
           params=SpikeDetectParams, category="Spike")
def spike_detect(p: SpikeDetectParams, **inputs) -> SpikeData:
    """Detect threshold crossings and cut a waveform around each peak."""
    return detect_spikes(inputs["in"], p)
