"""Feature: phase-amplitude coupling — does the amplitude of a fast rhythm follow the phase of a slow one
(e.g. gamma bursts at a particular phase of theta)? Tort et al. 2010 (J Neurophysiol) modulation index.

    mi, dist = modulation_index(phase, amp, n_bins)
        the slow phase is cut into n_bins bins; dist = mean fast amplitude per bin, as shares (sums to 1).
        MI = (log n_bins − entropy(dist)) / log n_bins: 0 = the amplitude is the same at every phase, larger =
        it piles up at some phase (1 would be all of it in one bin). Typical values are small (10⁻⁴ … 10⁻²).
    preferred_phase(dist)   centre of the bin with the largest share (radians, −π … π; 0 = the slow wave's peak)
    surrogate_mis(phase, amp, n_bins, n, rng)
        MI of `n` copies with the amplitude circularly shifted by a random lag (10 … 90 % of the length): what
        MI looks like without coupling, for a z-score and a p-value.
"""
from __future__ import annotations

import numpy as np

MIN_SHIFT, MAX_SHIFT = 0.1, 0.9


def bin_edges(n_bins: int) -> np.ndarray:
    return np.linspace(-np.pi, np.pi, n_bins + 1)


def phase_distribution(phase: np.ndarray, amp: np.ndarray, n_bins: int) -> np.ndarray:
    phase, amp = np.asarray(phase, float), np.asarray(amp, float)
    ok = np.isfinite(phase) & np.isfinite(amp)          # a NaN phase is no phase: not counted (not in bin 0)
    if not ok.all():
        phase, amp = phase[ok], amp[ok]
        if not len(phase):                              # nothing to measure: NaN, not "no coupling"
            return np.full(n_bins, np.nan)
    idx = np.clip(((phase + np.pi) / (2 * np.pi) * n_bins).astype(int), 0, n_bins - 1)
    sums = np.bincount(idx, weights=amp, minlength=n_bins)
    counts = np.bincount(idx, minlength=n_bins)
    means = np.where(counts > 0, sums / np.maximum(counts, 1), 0.0)
    total = means.sum()
    return means / total if total > 0 else np.full(n_bins, 1.0 / n_bins)


def mi_of(dist: np.ndarray) -> float:
    if not np.isfinite(dist).all():
        return float("nan")
    n = len(dist)
    p = dist[dist > 0]
    return float((np.log(n) + np.sum(p * np.log(p))) / np.log(n))


def modulation_index(phase: np.ndarray, amp: np.ndarray, n_bins: int = 18) -> tuple[float, np.ndarray]:
    dist = phase_distribution(phase, amp, n_bins)
    return mi_of(dist), dist


def preferred_phase(dist: np.ndarray) -> float:
    if not np.isfinite(dist).all():
        return float("nan")
    e = bin_edges(len(dist))
    k = int(np.argmax(dist))
    return float((e[k] + e[k + 1]) / 2)


def surrogate_mis(phase: np.ndarray, amp: np.ndarray, n_bins: int, n: int, rng: np.random.Generator) -> np.ndarray:
    phase, amp = np.asarray(phase, float), np.asarray(amp, float)
    ok = np.isfinite(phase) & np.isfinite(amp)   # shift only the samples that are numbers (as if cut out)
    if not ok.all():
        phase, amp = phase[ok], amp[ok]
    m = len(amp)
    lo, hi = max(1, int(MIN_SHIFT * m)), max(2, int(MAX_SHIFT * m))
    out = np.empty(n)
    for k in range(n):
        out[k] = mi_of(phase_distribution(phase, np.roll(amp, int(rng.integers(lo, hi))), n_bins))
    return out
