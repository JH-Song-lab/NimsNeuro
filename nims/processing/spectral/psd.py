"""Block: power spectral density (Welch). Legacy UItest.psd / pushButton_runPSD_pressed.

Annotation aware: bad channels are skipped and bad time intervals are left out — Welch runs on
every clean segment separately and the segment PSDs are averaged, weighted by segment length.
Without annotations the result is exactly scipy.signal.welch on the whole recording (legacy).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from nims.core.channels import select_rows
from nims.core.params import param, to_dict
from nims.core.registry import processor
from nims.core.warnings import warn
from nims.data import SignalData, SpectrumData
from nims.data.annotations import good_segments


@dataclass
class PSDParams:
    segment: float = param(10.0, label="Segment length (s)", min=0.001, decimals=3,
                           help="Welch nperseg = fs × segment (legacy: 10 s)")
    channels: str = param("all", label="Channels")
    average: bool = param(False, label="Average channels", help="Legacy 'averaging': mean PSD of the channels")


def drop_bad_rows(x: SignalData, rows: list[int]) -> list[int]:
    """`rows` without the channels marked bad (raises if nothing is left)."""
    bad = set(x.bad_channels)
    kept = [r for r in rows if x.channels[r] not in bad]
    if not kept:
        raise ValueError("Every selected channel is marked bad")
    if len(kept) < len(rows):
        warn(f"PSD: skipped {len(rows) - len(kept)} bad channel(s)")
    return kept


def welch_clean(x: SignalData, rows: list[int], segment_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Welch PSD of data rows `rows`, using only samples outside bad intervals.

    Each clean segment long enough for one Welch window is analysed on its own; the results are
    averaged with weights = segment length. Returns (freqs, pxx[len(rows), n_freqs]).
    """
    if x.n_samples == 0:
        raise ValueError("No samples")
    nperseg = min(int(x.fs * segment_s), x.n_samples)
    segs = good_segments(x) if x.bad_intervals else [(0, x.n_samples)]
    if not segs:
        raise ValueError("The whole recording is marked bad")
    longest = max(b - a for a, b in segs)
    if longest < nperseg:
        warn(f"PSD: longest clean segment is {longest / x.fs:.3g} s — segment length reduced to it")
        nperseg = longest
    used = [(a, b) for a, b in segs if b - a >= nperseg]
    if len(used) < len(segs):
        warn(f"PSD: {len(segs) - len(used)} clean segment(s) shorter than the segment length were skipped")
    data = x.data[rows]
    if len(used) == 1 and used[0] == (0, x.n_samples):
        return signal.welch(data, fs=x.fs, nperseg=nperseg, axis=-1)  # no annotations: plain Welch
    total, acc, freqs = 0, None, None
    for a, b in used:
        freqs, pxx = signal.welch(data[:, a:b], fs=x.fs, nperseg=nperseg, axis=-1)
        w = b - a
        acc = pxx.astype(np.float64) * w if acc is None else acc + pxx * w
        total += w
    return freqs, (acc / total).astype(data.dtype if data.dtype.kind == "f" else np.float64)


def compute_psd(x: SignalData, segment: float, channels: str = "all", average: bool = False,
                history: dict | None = None) -> SpectrumData:
    rows = drop_bad_rows(x, select_rows(x.channels, channels))
    freqs, pxx = welch_clean(x, rows, segment)
    chans = [x.channels[r] for r in rows]
    names = [x.channel_names[r] for r in rows] if x.channel_names else []
    if average:
        pxx = pxx.mean(axis=0, keepdims=True)
        chans, names = ["mean"], [f"mean of {len(rows)} ch"]
    step = history or {"op": "PSD", "segment": segment, "channels": channels, "average": average}
    return SpectrumData(freqs=freqs, psd=pxx, averaged=average,
                        **dict(x.inherit(), channels=chans, channel_names=names,
                               history=list(x.history) + [step]))


@processor("PSD", inputs={"in": SignalData}, outputs={"out": SpectrumData}, params=PSDParams, category="Spectral")
def psd(p: PSDParams, **inputs) -> SpectrumData:
    """Welch power spectral density per channel (or averaged over channels).
    Bad channels are skipped; bad intervals are left out (Welch per clean segment)."""
    return compute_psd(inputs["in"], p.segment, p.channels, p.average, {"op": "PSD", **to_dict(p)})
