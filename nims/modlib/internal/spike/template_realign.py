"""Analysis: align every spike of a unit to the unit's own template (mean waveform) — after sorting.

A threshold detector marks each spike at a fixed point (its negative or positive peak). That point carries the noise
of one sample: it is chosen *because* it is the most extreme, so aligned waveforms are pinched there, the mean is
too tall and sharp at the peak, and spikes of one neuron are jittered against each other. Once the units are known,
each spike can instead be placed where its whole waveform matches the unit's template best:

  1. template = mean of the unit's spikes cut at their current points;
  2. each spike moves (in all, never more than ± max_shift samples from where it was detected) to where the
     recording correlates best with the template
     (normalised correlation of the mean-removed snippets: shape, not size); a spike whose best correlation stays
     under `min_corr` is not moved (it matches its unit poorly; moving it would only fit noise);
  3. 1–2 again, `iterations` times or until nothing moves;
  4. the unit as a whole is moved by one offset so that its template's reference point (trough, peak, or the larger
     of the two) sits at the snippet's detection point again — the time convention of Spike Detection stays, only
     the noise of the single extreme sample is gone.

Only whole samples are used (the spike times are sample numbers). A spike moved onto another spike of its channel
(within `double_ms`) was the same event detected twice: the one that matches its template less well is dropped.

    result = realign_channel(row, peaks, labels, pre, post, max_shift, iterations, min_corr, reference)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

TROUGH, PEAK, LARGER = "Trough (negative peak)", "Peak (positive peak)", "Larger of the two"
REFERENCES = [LARGER, TROUGH, PEAK]
CHUNK = 256


def cut(row: np.ndarray, peaks: np.ndarray, pre: int, post: int) -> np.ndarray:
    """Snippets (n, pre + post) of `row` around `peaks` (all of them must fit inside the row)."""
    return np.asarray(row, np.float64)[np.asarray(peaks, np.int64)[:, None] + np.arange(-pre, post)[None, :]]


def fits(peaks: np.ndarray, n: int, pre: int, post: int, margin: int) -> np.ndarray:
    return (peaks - pre - margin >= 0) & (peaks + post + margin <= n)


def best_shifts(row: np.ndarray, peaks: np.ndarray, template: np.ndarray, pre: int, post: int,
                max_shift: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(shift in samples, correlation at that shift, correlation where the spike is now) of each peak.

    The template has its mean removed, so a snippet's own mean drops out of the dot product; the snippet's
    spread comes from running sums. Nothing is copied per shift (a view slides over each spike's stretch)."""
    n = len(peaks)
    shift, best, now = np.zeros(n, np.int64), np.full(n, np.nan), np.full(n, np.nan)
    t = np.asarray(template, np.float64) - np.mean(template)
    norm = np.linalg.norm(t)
    if n == 0 or norm == 0:
        return shift, best, now
    t /= norm
    length = pre + post
    data = np.asarray(row, np.float64)
    ok = np.flatnonzero(fits(peaks, len(data), pre, post, max_shift))
    span = np.arange(-pre - max_shift, post + max_shift)
    for a in range(0, len(ok), 4 * CHUNK):
        i = ok[a:a + 4 * CHUNK]
        w = data[peaks[i][:, None] + span[None, :]]                       # (spikes, length + 2 · max_shift)
        windows = np.lib.stride_tricks.sliding_window_view(w, length, axis=1)   # (spikes, shifts, length) view
        dot = windows @ t
        c1 = np.concatenate([np.zeros((len(i), 1)), np.cumsum(w, axis=1)], axis=1)
        c2 = np.concatenate([np.zeros((len(i), 1)), np.cumsum(w * w, axis=1)], axis=1)
        s1 = c1[:, length:] - c1[:, :-length]
        s2 = c2[:, length:] - c2[:, :-length]
        spread = np.sqrt(np.maximum(s2 - s1 * s1 / length, 1e-12))
        score = dot / spread
        k = np.argmax(score, axis=1)
        shift[i] = k - max_shift
        best[i] = score[np.arange(len(i)), k]
        now[i] = score[:, max_shift]
    return shift, best, now


def pca_fast(waveforms: np.ndarray, n_components: int) -> np.ndarray:
    """PCA scores from the eigenvectors of the samples' covariance (few samples per snippet: much faster than an
    SVD of every spike); zeros past the available components."""
    X = np.asarray(waveforms, np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    vals, vecs = np.linalg.eigh(Xc.T @ Xc)
    order = np.argsort(vals)[::-1][:n_components]
    scores = Xc @ vecs[:, order]
    if scores.shape[1] < n_components:
        scores = np.hstack([scores, np.zeros((len(X), n_components - scores.shape[1]))])
    return scores


def reference_offset(template: np.ndarray, pre: int, reference: str) -> int:
    """Samples to move a unit so its template's reference point sits at `pre`."""
    t = np.asarray(template, np.float64)
    if reference == TROUGH:
        k = int(np.argmin(t))
    elif reference == PEAK:
        k = int(np.argmax(t))
    else:
        k = int(np.argmin(t)) if abs(t.min()) >= abs(t.max()) else int(np.argmax(t))
    return k - pre


@dataclass
class UnitShift:
    label: int
    spikes: int
    moved: int = 0                   # spikes moved by step 2 (before the unit's common offset)
    low_corr: int = 0                # spikes left where they were (best correlation under min_corr)
    offset: int = 0                  # the unit's common offset (samples)
    shifts: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))   # total move of each spike
    corr_before: float = float("nan")
    corr_after: float = float("nan")
    iterations: int = 0


def realign_unit(row: np.ndarray, peaks: np.ndarray, pre: int, post: int, max_shift: int, iterations: int,
                 min_corr: float, reference: str) -> tuple[np.ndarray, UnitShift, np.ndarray]:
    """(new peaks, what happened, correlation of each spike with the final template) for one unit."""
    peaks = np.asarray(peaks, np.int64)
    info = UnitShift(label=-1, spikes=len(peaks))
    n = len(row)
    inside = fits(peaks, n, pre, post, 2 * max_shift + pre + post)   # room for the search and the common offset
    if inside.sum() < 2:
        info.shifts = np.zeros(len(peaks), np.int64)
        return peaks.copy(), info, np.full(len(peaks), np.nan)
    cur = peaks.copy()
    moved_any = np.zeros(len(peaks), bool)
    for it in range(max(1, iterations)):
        template = cut(row, cur[inside], pre, post).mean(axis=0)
        shift, best, now = best_shifts(row, cur, template, pre, post, max_shift)
        if it == 0:
            info.corr_before = float(np.nanmean(now[inside]))
        ok = inside & np.isfinite(best) & (best >= min_corr) & (shift != 0)
        ok &= np.abs(cur + shift - peaks) <= max_shift        # never further than max_shift from the detection
        info.iterations = it + 1
        if not ok.any():
            break
        cur[ok] += shift[ok]
        moved_any |= ok
    template = cut(row, cur[inside], pre, post).mean(axis=0)
    _, best, _ = best_shifts(row, cur, template, pre, post, max_shift)
    info.low_corr = int((inside & np.isfinite(best) & (best < min_corr)).sum())
    off = reference_offset(template, pre, reference)
    if off:
        room = fits(cur + off, n, pre, post, 0)
        cur = np.where(room, cur + off, cur)
    info.offset = int(off)
    info.moved = int(moved_any.sum())
    final = cut(row, cur[inside], pre, post).mean(axis=0)
    _, _, now = best_shifts(row, cur, final, pre, post, 0)
    info.corr_after = float(np.nanmean(now[inside]))
    info.shifts = cur - peaks
    return cur, info, now


def drop_doubles(peaks: np.ndarray, score: np.ndarray, tolerance: int) -> np.ndarray:
    """Mask of spikes to drop: of spikes within `tolerance` samples of each other, all but the best-matching one."""
    order = np.argsort(peaks, kind="stable")
    drop = np.zeros(len(peaks), bool)
    keep_i = None
    for i in order:
        if keep_i is not None and peaks[i] - peaks[keep_i] <= tolerance:
            si, sk = score[i], score[keep_i]
            if np.isfinite(si) and (not np.isfinite(sk) or si > sk):
                drop[keep_i] = True
                keep_i = i
            else:
                drop[i] = True
        else:
            keep_i = i
    return drop
