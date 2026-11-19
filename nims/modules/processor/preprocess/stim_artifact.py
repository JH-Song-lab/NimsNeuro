"""Block: Stimulation artifact removal — replace the samples around every stimulation pulse.

Pulse times come from the `events` input when it is connected, otherwise from the events stored in
the recording (SignalData.event_times, e.g. a stimulation trigger). `Event labels` keeps only some
labels ("stim"; empty = every event), ticked in the editor window (double-click the block) from the
labels of the events input (or of the recording). For each pulse the window from `before` ms before to `after`
ms after the pulse (the pulse sample included) is replaced on every channel:

  * Linear interpolation: a straight line from the last sample before the window to the first
    sample after it.
  * Cubic (smooth join): a smooth cubic curve (PCHIP) fitted to `context` ms of data on both sides,
    so the slope continues across the window. Falls back to linear when the context is too short.
  * Mean of surrounding samples: a constant, the mean of `context` ms before and after the window.
  * Zero: set to 0 (only sensible for high-pass filtered data).

Windows that overlap or touch (pulse trains faster than the window) are joined into one window, and
context samples never come from a neighbouring window. A window at the start or end of the recording
has data on one side only: it is filled with that side's value (zero if the whole recording is
covered). Pulses outside the recording are ignored. Bad channel / interval marks are kept.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nims.framework.core.params import param, split_list, to_dict
from nims.framework.core.registry import processor
from nims.framework.core.warnings import warn
from nims.framework.datatype import EventData, SignalData
from nims.framework.core.pickers import labels_pick
from nims.modlib.internal.preprocess.blanking import CUBIC, LINEAR, MEAN, METHODS, merge_windows, remove_windows

BLOCK_NAME = "Stim artifact removal"


@dataclass
class StimArtifactParams:
    before_ms: float = param(0.5, label="Before pulse (ms)", min=0.0, decimals=3,
                             help="Start of the replaced window, before each pulse")
    after_ms: float = param(2.0, label="After pulse (ms)", min=0.0, decimals=3,
                            help="End of the replaced window, after each pulse")
    method: str = param(LINEAR, label="Method", choices=METHODS)
    context_ms: float = param(1.0, label="Context (ms)", min=0.0, decimals=3,
                              help="Cubic / Mean: length of data used on each side of the window",
                              show=lambda p: p.method in (CUBIC, MEAN))
    labels: str = param("", label="Event labels",
                        help="Only events with these labels (nothing chosen = all events)",
                        pick=labels_pick("events", "in"))


def pulse_samples(x: SignalData, ev: EventData | None, labels_text: str) -> np.ndarray:
    """Sample index (from the recording start) of each selected pulse."""
    if ev is not None:
        times, labels = np.asarray(ev.times, float), list(ev.labels)
        where = "the connected events"
    else:
        times = np.asarray(x.event_times, float).ravel()
        labels = [str(s) for s in x.event_labels]
        labels = labels[:len(times)] + [""] * max(0, len(times) - len(labels))
        where = "the recording"
    if not len(times):
        raise ValueError("Stim artifact removal: no stimulation events. Connect an Events block to the "
                         "'events' input, or use a recording that stores its stimulation events.")
    wanted = split_list(labels_text)
    if wanted:
        keep = np.array([s in set(wanted) for s in labels], bool)
        if not keep.any():
            raise ValueError(f'Stim artifact removal: no events with labels "{labels_text}" in {where}. '
                             f"Labels found: {', '.join(sorted(set(labels))) or '-'}")
        times = times[keep]
    return np.round((times - x.t0) * x.fs).astype(np.int64)


@processor(BLOCK_NAME, inputs={"in": SignalData, "events?": EventData}, outputs={"out": SignalData},
           params=StimArtifactParams, window="Settings form")
def stim_artifact(p: StimArtifactParams, **inputs) -> SignalData:
    """Replace the samples around each stimulation pulse (interpolation, mean of the surroundings or zero)."""
    x: SignalData = inputs["in"]
    ev: EventData | None = inputs.get("events")
    n = x.n_samples
    if n == 0:
        raise ValueError("Empty signal.")
    pulses = pulse_samples(x, ev, p.labels)
    nb, na = int(round(p.before_ms * x.fs / 1000.0)), int(round(p.after_ms * x.fs / 1000.0))
    starts, ends = np.clip(pulses - nb, 0, n), np.clip(pulses + na + 1, 0, n)
    inside = ends > starts
    if (~inside).any():
        warn(f"{int((~inside).sum())} pulse(s) are outside the recording and were ignored.")
    s, e = merge_windows(starts[inside], ends[inside])
    if not len(s):
        raise ValueError("Stim artifact removal: every pulse is outside the recording "
                         "(check that the events belong to this recording).")
    edge = int((s[0] == 0) + (e[-1] == n))
    if edge:
        warn(f"{edge} window(s) touch the start/end of the recording: filled from one side only.")
    ctx = int(round(p.context_ms * x.fs / 1000.0))
    y = remove_windows(x.data, s, e, p.method, ctx)

    blanked = int((e - s).sum())
    if blanked > 0.5 * n:
        warn(f"{blanked / n:.0%} of the recording was replaced: the window may be too long for this pulse rate.")
    step = {"op": BLOCK_NAME, **to_dict(p), "pulses": int(inside.sum()), "windows": int(len(s)),
            "replaced_fraction": round(blanked / n, 6), "events_from": "input" if ev is not None else "recording"}
    return x.derive(y, step)
