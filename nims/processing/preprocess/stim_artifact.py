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
from scipy.interpolate import PchipInterpolator

from nims.framework.core.params import param, split_list, to_dict
from nims.framework.core.registry import processor
from nims.framework.core.warnings import warn
from nims.framework.datatype import EventData, SignalData

from nims.processing._pickers import labels_pick

from ._shared import CATEGORY

BLOCK_NAME = "Stim artifact removal"
LINEAR = "Linear interpolation"
CUBIC = "Cubic (smooth join)"
MEAN = "Mean of surrounding samples"
ZERO = "Zero"
CHUNK_ELEMENTS = 1 << 22


@dataclass
class StimArtifactParams:
    before_ms: float = param(0.5, label="Before pulse (ms)", min=0.0, decimals=3,
                             help="Start of the replaced window, before each pulse")
    after_ms: float = param(2.0, label="After pulse (ms)", min=0.0, decimals=3,
                            help="End of the replaced window, after each pulse")
    method: str = param(LINEAR, label="Method", choices=[LINEAR, CUBIC, MEAN, ZERO])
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


def merge_windows(starts: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sort and join [start, end) windows that overlap or touch."""
    if not len(starts):
        return starts, ends
    order = np.argsort(starts, kind="stable")
    s, e = starts[order], ends[order]
    reach = np.maximum.accumulate(e)
    new = np.ones(len(s), bool)
    new[1:] = s[1:] > reach[:-1]
    idx = np.flatnonzero(new)
    return s[idx], np.maximum.reduceat(e, idx)


def _ranges(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Concatenation of arange(lo_k, hi_k) over k (vectorized)."""
    lengths = hi - lo
    return np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths) + np.repeat(lo, lengths)


def _side_means(data, lo, hi):
    """(C, m) mean of data[:, lo_k:hi_k] per window (NaN where empty)."""
    out = np.full((data.shape[0], len(lo)), np.nan)
    ok = np.flatnonzero(hi > lo)
    if len(ok):
        lengths = hi[ok] - lo[ok]
        vals = np.asarray(data[:, _ranges(lo[ok], hi[ok])], np.float64)
        out[:, ok] = np.add.reduceat(vals, np.cumsum(lengths) - lengths, axis=1) / lengths
    return out


def _fill_ramp(y, s, e, left, right, ramp: bool):
    """Write left -> right (linear ramp, or the constant mean) into the windows [s, e)."""
    lengths = e - s
    seg = np.repeat(np.arange(len(s)), lengths)
    cols = _ranges(s, e)
    if ramp:
        w = (cols - (s[seg] - 1)) / (lengths[seg] + 1.0)
        y[:, cols] = left[:, seg] * (1 - w) + right[:, seg] * w
    else:
        y[:, cols] = 0.5 * (left[:, seg] + right[:, seg])


def _one_sided(left, right):
    """Windows at the recording edges: copy the available side; zero when neither side exists."""
    left, right = left.copy(), right.copy()
    nl, nr = np.isnan(left), np.isnan(right)
    left[nl] = right[nl]
    right[nr] = left[nr]
    left[np.isnan(left)] = 0.0
    right[np.isnan(right)] = 0.0
    return left, right


def remove_windows(data: np.ndarray, s: np.ndarray, e: np.ndarray, method: str, ctx: int) -> np.ndarray:
    """float32 copy of `data` with the merged windows [s, e) replaced."""
    y = np.array(data, dtype=np.float32, copy=True)
    n = y.shape[1]
    if not len(s):
        return y
    if method == ZERO:
        for a, b in zip(s, e):
            y[:, a:b] = 0.0
        return y
    prev_end = np.concatenate([[0], e[:-1]])
    next_start = np.concatenate([s[1:], [n]])
    c = 1 if method == LINEAR else max(1, ctx)
    lo_l, hi_l = np.maximum(s - c, prev_end), s
    lo_r, hi_r = e, np.minimum(e + c, next_start)

    if method == CUBIC:
        for k in range(len(s)):
            xs = np.concatenate([np.arange(lo_l[k], hi_l[k]), np.arange(lo_r[k], hi_r[k])])
            if hi_l[k] - lo_l[k] >= 2 and hi_r[k] - lo_r[k] >= 2:
                f = PchipInterpolator(xs, np.asarray(data[:, xs], np.float64), axis=1)
                y[:, s[k]:e[k]] = f(np.arange(s[k], e[k]))
            else:   # too little context (or a recording edge): linear between the nearest samples
                left, right = _one_sided(_side_means(data, np.maximum(s[k:k + 1] - 1, prev_end[k:k + 1]), s[k:k + 1]),
                                         _side_means(data, e[k:k + 1], np.minimum(e[k:k + 1] + 1, next_start[k:k + 1])))
                _fill_ramp(y, s[k:k + 1], e[k:k + 1], left, right, ramp=True)
        return y

    # Linear / Mean: vectorized over chunks of windows (bounded memory)
    cum = np.cumsum(e - s + 2 * c)
    per = max(1, CHUNK_ELEMENTS // max(1, y.shape[0]))
    a = 0
    while a < len(s):
        b = max(a + 1, int(np.searchsorted(cum, (cum[a - 1] if a else 0) + per, side="right")))
        sl = slice(a, b)
        left, right = _one_sided(_side_means(data, lo_l[sl], hi_l[sl]), _side_means(data, lo_r[sl], hi_r[sl]))
        _fill_ramp(y, s[sl], e[sl], left, right, ramp=method == LINEAR)
        a = b
    return y


@processor(BLOCK_NAME, inputs={"in": SignalData, "events?": EventData}, outputs={"out": SignalData},
           params=StimArtifactParams, category=CATEGORY, window="Settings form")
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
