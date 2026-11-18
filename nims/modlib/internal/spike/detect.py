"""Analysis: threshold spike detection on every selected channel, used by Spike Detection. Legacy UItest.runSpikeDetection.

Artifact annotations are respected: channels in x.bad_channels are skipped and peaks inside
x.bad_intervals are dropped (without annotations the result is exactly the legacy one).

The per-channel helpers (channel_peaks, snippets, assemble_spikes) let Spike Detection detect each
channel with its own threshold and reuse the channels whose settings did not change.

align_peaks puts every spike on the same phase: with both thresholds a spike is marked where its larger
deflection is, so biphasic spikes end up on their trough or on their peak; aligned on the negative (or
positive) peak nearby, every waveform lines up for the averages and the clustering.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nims.framework.core.channels import select_rows
from nims.framework.core.params import param, to_dict
from nims.framework.datatype import SignalData, SpikeData
from nims.framework.datatype.annotations import in_bad_intervals

from nims.modlib.internal.spike.threshold import BOTH, HIGH, LOW, detect_peaks, merge_ticks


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


def window_samples(fs: float, pre_ms: float, post_ms: float) -> tuple[int, int]:
    """(pre, post) snippet lengths in samples."""
    pre, post = round(pre_ms / 1000 * fs), round(post_ms / 1000 * fs)
    if pre + post <= 0:
        raise ValueError("Pre + post interval must be > 0.")
    return pre, post


def channel_peaks(x: SignalData, row: int, mode: str, high: float, low: float, pre: int, post: int,
                  merge: int) -> np.ndarray:
    """Peak sample indices of one data row, without the peaks inside x.bad_intervals."""
    pk = detect_peaks(x.data[row], mode, high, low, pre, post, merge)
    if len(pk) and x.bad_intervals:
        pk = pk[~in_bad_intervals(x, getattr(x, "t0", 0.0) + pk / x.fs)]
    return pk


AS_DETECTED, NEGATIVE, POSITIVE = "Detected peak", "Negative peak", "Positive peak"
ALIGNS = [AS_DETECTED, NEGATIVE, POSITIVE]


def align_peaks(data: np.ndarray, peaks: np.ndarray, align: str, within: int, pre: int, post: int) -> np.ndarray:
    """Peaks moved onto the lowest (NEGATIVE) or highest (POSITIVE) sample within ± `within` samples; spikes
    that land on the same sample count once, and those whose window would leave the data are dropped."""
    peaks = np.asarray(peaks, np.int64)
    if align == AS_DETECTED or within <= 0 or len(peaks) == 0:
        return peaks
    n = len(data)
    near = np.clip(peaks[:, None] + np.arange(-within, within + 1)[None, :], 0, n - 1)
    values = np.asarray(data)[near]
    pick = np.argmin(values, axis=1) if align == NEGATIVE else np.argmax(values, axis=1)
    new = near[np.arange(len(peaks)), pick]
    new = new[(new - pre > 0) & (new + post < n - 1)]
    return np.unique(new)


def snippets(data: np.ndarray, peaks: np.ndarray, pre: int, post: int) -> np.ndarray:
    """(n_peaks, pre + post) float32 waveforms around each peak."""
    return np.asarray(data[peaks[:, None] + np.arange(-pre, post)[None, :]], dtype=np.float32).reshape(
        len(peaks), pre + post)


def assemble_spikes(template, parts: list, pre: int, post: int, t0: float, detection: dict,
                    history: list) -> SpikeData:
    """One SpikeData from [(channel id, peak indices, waveforms)] (channel order kept).
    `template`: the object whose channels / fs / annotations the result carries."""
    parts = [p for p in parts if len(p[1])]
    width = pre + post
    return SpikeData(
        waveforms=np.concatenate([w for _, _, w in parts]).astype(np.float32, copy=False) if parts
        else np.zeros((0, width), np.float32),
        spike_channel=np.concatenate([np.full(len(pk), ch) for ch, pk, _ in parts]) if parts
        else np.zeros(0, np.int64),
        peak_index=np.concatenate([pk for _, pk, _ in parts]).astype(np.int64, copy=False) if parts
        else np.zeros(0, np.int64),
        pre=pre, post=post, t0=t0, detection=detection, **dict(template.inherit(), history=history),
    )


def detect_spikes(x: SignalData, p: SpikeDetectParams, rows: list[int] | None = None,
                  op: str = "Spike Detect") -> SpikeData:
    """Detect spikes on the given data rows (default: p.channels), skipping annotated artifacts."""
    if rows is None:
        rows = select_rows(x.channels, p.channels)
    if x.bad_channels:
        bad = set(x.bad_channels)
        rows = [r for r in rows if x.channels[r] not in bad]
    pre, post = window_samples(x.fs, p.pre_ms, p.post_ms)
    merge = merge_ticks(p.mode, pre, post, p.merge_ms / 1000, x.fs)
    parts = []
    for r in rows:
        pk = channel_peaks(x, r, p.mode, p.high, p.low, pre, post, merge)
        parts.append((x.channels[r], pk, snippets(x.data[r], pk, pre, post)))
    return assemble_spikes(x, parts, pre, post, getattr(x, "t0", 0.0), to_dict(p),
                           list(x.history) + [{"op": op, **to_dict(p)}])
