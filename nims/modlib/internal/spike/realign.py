"""Analysis: find misplaced spikes again — re-detection at the place that matches a unit's shape.

A threshold detector sometimes marks a spike at the wrong point (on its other phase, on a shoulder, a little
early or late): its waveform is then shifted against the unit's others and lands in a cluster of its own.
realign_peaks moves each such peak by up to ± max_shift samples to where the recording matches the unit's
average best (normalised correlation: shape, not size), then onto the extreme sample nearby (± SNAP, in the
average's direction) — the point a threshold detector marks — so the waveform cut there lines up with the unit.

A moved spike that lands on another spike of the channel was a second detection of the same event
(double_detections): it is dropped rather than counted twice.

source_row checks that a recording is the signal the spikes were cut from (waveforms are cut again from it).
"""
from __future__ import annotations

import numpy as np

CHUNK = 256          # spikes per vectorised step
CHECKED = 8          # spikes compared to tell the detection's signal
SNAP = 2             # samples searched for the extreme after the shape match


def realign_peaks(row: np.ndarray, peaks: np.ndarray, template: np.ndarray, pre: int, post: int,
                  max_shift: int) -> np.ndarray:
    """Peak samples moved by up to ± max_shift to where `row` matches `template` best (pre + post samples).
    Peaks too close to the ends of the recording to search stay where they are."""
    peaks = np.asarray(peaks, np.int64)
    out = peaks.copy()
    t = np.asarray(template, np.float64)
    t = t - t.mean()
    norm = np.linalg.norm(t)
    if len(peaks) == 0 or max_shift <= 0 or norm == 0:
        return out
    t /= norm
    sign = -1.0 if 0 <= pre < len(template) and template[pre] < 0 else 1.0   # the unit's peak direction
    shifts = np.arange(-max_shift, max_shift + 1)
    offsets = shifts[:, None] + np.arange(-pre, post)[None, :]          # (shifts, samples)
    snap = np.arange(-SNAP, SNAP + 1)
    ok = np.flatnonzero((peaks - pre - max_shift - SNAP >= 0) & (peaks + post + max_shift + SNAP <= len(row)))
    data = np.asarray(row, np.float64)
    for a in range(0, len(ok), CHUNK):
        i = ok[a:a + CHUNK]
        seg = data[peaks[i][:, None, None] + offsets[None]]              # (spikes, shifts, samples)
        seg = seg - seg.mean(axis=2, keepdims=True)
        score = (seg @ t) / np.maximum(np.linalg.norm(seg, axis=2), 1e-12)
        best = peaks[i] + shifts[np.argmax(score, axis=1)]
        near = best[:, None] + snap[None, :]
        out[i] = best + snap[np.argmax(sign * data[near], axis=1)]
    return out


def double_detections(new_peaks: np.ndarray, other_peaks: np.ndarray, tolerance: int) -> np.ndarray:
    """Mask of `new_peaks` within `tolerance` samples of another spike (of `other_peaks`, or an earlier one of
    `new_peaks` itself)."""
    new_peaks = np.asarray(new_peaks, np.int64)
    dup = np.zeros(len(new_peaks), bool)
    others = np.sort(np.asarray(other_peaks, np.int64))
    if len(others):
        j = np.searchsorted(others, new_peaks)
        left = np.abs(new_peaks - others[np.clip(j - 1, 0, len(others) - 1)])
        right = np.abs(others[np.clip(j, 0, len(others) - 1)] - new_peaks)
        dup = np.minimum(left, right) <= tolerance
    order = np.argsort(new_peaks, kind="stable")
    last = None
    for i in order:                 # the first of several moved onto the same event stays
        if dup[i]:
            continue
        if last is not None and new_peaks[i] - last <= tolerance:
            dup[i] = True
        else:
            last = new_peaks[i]
    return dup


def source_row(x, s, ch, idx: np.ndarray) -> int | None:
    """Data row of channel `ch` in recording `x` when `x` is the signal spikes `s` were cut from, else None.
    `idx`: spikes of that channel (a few of them are compared sample by sample)."""
    if x is None or ch not in getattr(x, "channels", ()) or not s.has_waveforms:   # nothing to compare with
        return None
    if abs(float(x.fs) - float(s.fs)) > 1e-6 or abs(float(getattr(x, "t0", 0.0)) - float(s.t0)) > 0.5 / x.fs:
        return None
    row = x.row_of(ch)
    pk = s.peak_index[idx]
    inside = idx[(pk - s.pre >= 0) & (pk + s.post <= x.n_samples)]
    if len(inside) == 0:
        return None
    for i in inside[np.linspace(0, len(inside) - 1, min(CHECKED, len(inside))).astype(int)]:
        p = int(s.peak_index[i])
        seg = np.asarray(x.data[row, p - s.pre:p + s.post], np.float64)
        w = np.asarray(s.waveforms[i], np.float64)
        if not np.allclose(seg, w, rtol=1e-4, atol=1e-3 * max(1.0, float(np.abs(w).max()))):
            return None
    return row
