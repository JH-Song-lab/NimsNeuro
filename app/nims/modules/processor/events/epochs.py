"""Block: Epochs — cut the signal into windows around events (or into fixed windows).

  * With events connected: one epoch per event, from `before` s before to `after` s after the event.
    `labels` keeps only some event labels ("stim, tone"; empty = all).
  * Without events: consecutive windows of `length` s every `step` s (0 = no overlap) from the start.

Epochs that do not fit in the data are dropped (warning). With "Drop epochs with artifacts" an epoch
that overlaps a bad interval is dropped too. Baseline "mean before onset" subtracts each channel's mean
over the pre-onset part of the epoch. Channels, names and bad channel marks are kept.
The block face shows only the settings that apply (events connected or not); the event labels are
ticked in the editor window (double-click the block) from the labels of the events input.
The output is Epoched data (epochs × channels × samples); "Epoch average" turns it back into a signal.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nims.api import signal_bytes
from nims.api import EpochedData, EventData, SignalData, labels_pick, param, processor, split_list, to_dict, warn

BLOCK_NAME = "Epochs"
BASELINES = ["none", "mean before onset"]
MAX_BYTES = 4 * 1024 ** 3


def _with_events(p, ports) -> bool:
    return "events" in ports


def _without_events(p, ports) -> bool:
    return "events" not in ports


@dataclass
class EpochsParams:
    before: float = param(0.2, label="Before (s)", min=0.0, decimals=4, help="Time before each event",
                          show=_with_events)
    after: float = param(0.8, label="After (s)", min=0.0, decimals=4, help="Time after each event",
                         show=_with_events)
    labels: str = param("", label="Event labels", help="Only events with these labels (nothing chosen = all)",
                        show=_with_events, pick=labels_pick("events"))
    baseline: str = param("none", label="Baseline", choices=BASELINES, show=_with_events)
    reject_bad: bool = param(True, label="Drop epochs with artifacts",
                             help="Drop epochs that overlap a bad interval")
    length: float = param(1.0, label="Window (s)", min=0.0, decimals=4,
                          help="Without events: length of each window", show=_without_events)
    step: float = param(0.0, label="Step (s)", min=0.0, decimals=4,
                        help="Without events: distance between window starts (0 = window length)",
                        show=_without_events)


def _epoch_count(p: EpochsParams, inputs) -> tuple[int, int]:
    """(epochs at most, samples per epoch). Events not known yet (the Run check sizes the blocks before any event
    exists): epochs as long as the window, two per window length (overlapping) over the whole signal."""
    x, ev = inputs.get("in"), inputs.get("events")
    if ev is not None:
        width = max(1, int(round(p.before * x.fs)) + int(round(p.after * x.fs)))
        if isinstance(ev, EventData):
            return ev.n_events, width
        return 2 * max(1, x.n_samples // width), width
    width = max(1, int(round(p.length * x.fs)))
    step = max(1, int(round((p.step or p.length) * x.fs)))
    return max(0, (x.n_samples - width) // step + 1), width


def output(p: EpochsParams, inputs) -> int:
    x = inputs.get("in")
    n_ep, width = _epoch_count(p, inputs)
    return n_ep * x.n_channels * width * 4


def memory(p: EpochsParams, inputs) -> int:
    """Bytes needed: the epochs (float32) and their cutting."""
    return int(2.2 * output(p, inputs)) + int(0.05 * signal_bytes(inputs.get("in")))   # baseline: two copies


@processor(BLOCK_NAME, inputs={"in": SignalData, "events?": EventData}, outputs={"out": EpochedData},
           params=EpochsParams, window="Settings form", memory=memory, output=output,
           lazy=True)   # reads the epochs' windows only
def epochs(p: EpochsParams, **inputs) -> EpochedData:
    """Cut epochs around events (before / after the onset), or fixed windows when no events are connected."""
    x: SignalData = inputs["in"]
    ev: EventData | None = inputs.get("events")
    fs = x.fs
    if ev is not None:
        n_pre, n_post = int(round(p.before * fs)), int(round(p.after * fs))
        idx = ev.select(split_list(p.labels))
        if p.labels.strip() and not len(idx):
            raise ValueError(f'Epochs: no events with labels "{p.labels}". '
                             f"Labels in the input: {', '.join(sorted(set(ev.labels))) or '-'}")
        onsets = ev.times[idx]
        labels = [ev.labels[i] for i in idx]
        starts = np.round((onsets - x.t0) * fs).astype(np.int64) - n_pre
        t_pre = n_pre / fs
    else:
        n_pre, n_post = 0, int(round(p.length * fs))
        step = int(round((p.step or p.length) * fs))
        if n_post < 1 or step < 1:
            raise ValueError("Epochs: the window (and step) must be at least one sample long.")
        starts = np.arange(0, max(x.n_samples - n_post + 1, 0), step, dtype=np.int64)
        onsets = x.t0 + starts / fs
        labels = [""] * len(starts)
        t_pre = 0.0
    n = n_pre + n_post
    if n < 1:
        raise ValueError("Epochs: the epoch is shorter than one sample (set Before / After).")

    keep = (starts >= 0) & (starts + n <= x.n_samples)
    if (~keep).any():
        warn(f"Epochs: {int((~keep).sum())} epoch(s) do not fit in the data and were dropped")
    if p.reject_bad and x.bad_intervals:
        t_a = x.t0 + starts / fs
        t_b = t_a + n / fs
        bad = np.zeros(len(starts), bool)
        for a, b in x.bad_intervals:
            bad |= (t_a < b) & (t_b > a)
        dropped = int((bad & keep).sum())
        if dropped:
            warn(f"Epochs: {dropped} epoch(s) overlap a bad interval and were dropped")
        keep &= ~bad
    starts, onsets = starts[keep], np.asarray(onsets)[keep]
    labels = [s for s, k in zip(labels, keep) if k]
    if not len(starts):
        raise ValueError("Epochs: no epoch left (check the events, the window and the bad intervals).")
    size = len(starts) * x.n_channels * n * x.data.dtype.itemsize
    if size > MAX_BYTES:
        raise ValueError(f"Epochs: {len(starts)} epochs would need {size / 1e9:.1f} GB; "
                         f"use fewer events or a shorter window.")

    data = np.stack([x.data[:, s:s + n] for s in starts])
    if p.baseline == "mean before onset":
        if n_pre < 1:
            warn("Epochs: no samples before the onset, baseline not applied")
        else:
            if data.dtype.kind != "f":
                data = data.astype(np.float32)
            data = data - data[:, :, :n_pre].mean(axis=2, keepdims=True)
    step_info = {"op": BLOCK_NAME, "epochs": int(len(starts)), "events": ev is not None, **to_dict(p)}
    return EpochedData(data=data, epoch_onsets=onsets, t_pre=t_pre, epoch_labels=labels,
                       **dict(x.inherit(), history=list(x.history) + [step_info]))
