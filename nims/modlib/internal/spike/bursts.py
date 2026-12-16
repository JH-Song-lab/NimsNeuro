"""Feature: bursts in a spike train — stretches of closely spaced spikes, by two classic methods.

  max_interval_bursts(t, ...)       NeuroExplorer "Max interval": a burst starts at an interval ≤ `max_start`,
                                    goes on while intervals are ≤ `max_end`; bursts closer than `min_gap` are
                                    joined; bursts shorter than `min_duration` or with fewer than `min_spikes`
                                    spikes are dropped. Simple, and the limits are in seconds you choose.
  poisson_surprise_bursts(t, ...)   Legéndy & Salcman 1985: how unlikely so many spikes are in so short a time if
                                    the unit fired at random (Poisson) at its mean rate. Surprise S = −log10 P.
                                    A burst starts at two intervals shorter than half the mean interval, grows
                                    while S rises (looking up to `max_extend` spikes ahead), is then trimmed at
                                    its start while S rises, and is kept when S ≥ `min_surprise` and it has at
                                    least `min_spikes` spikes. Adapts to each unit's own rate.
Both take sorted spike times (s) and return [(first spike index, last spike index, surprise or NaN)].
"""
from __future__ import annotations

import numpy as np
from scipy.stats import poisson

NAN = float("nan")


def max_interval_bursts(t: np.ndarray, max_start: float, max_end: float, min_gap: float, min_duration: float,
                        min_spikes: int) -> list[tuple[int, int, float]]:
    t = np.asarray(t, float)
    n = len(t)
    if n < 2:
        return []
    isi = np.diff(t)
    found = []
    i = 0
    while i < n - 1:
        if isi[i] <= max_start:
            a = i
            j = i
            while j < n - 1 and isi[j] <= max_end:
                j += 1
            found.append([a, j])
            i = j + 1
        else:
            i += 1
    joined: list[list[int]] = []
    for a, b in found:
        if joined and t[a] - t[joined[-1][1]] < min_gap:
            joined[-1][1] = b
        else:
            joined.append([a, b])
    return [(a, b, NAN) for a, b in joined if b - a + 1 >= min_spikes and t[b] - t[a] >= min_duration]


def surprise(n_spikes: int, duration: float, rate: float) -> float:
    """−log10 of the chance of at least n_spikes spikes in `duration` s at a Poisson `rate`."""
    p = poisson.sf(n_spikes - 1, rate * duration)
    return float(-np.log10(max(p, 1e-300)))


def poisson_surprise_bursts(t: np.ndarray, min_surprise: float = 3.0, min_spikes: int = 3,
                            max_extend: int = 10, rate: float | None = None) -> list[tuple[int, int, float]]:
    """`rate`: the unit's mean rate to compare with (default: from `t`; given when `t` is one clean stretch of a
    longer train)."""
    t = np.asarray(t, float)
    n = len(t)
    if n < 3 or t[-1] <= t[0]:
        return []
    if not rate or rate <= 0:
        rate = (n - 1) / (t[-1] - t[0])
    half = 0.5 / rate
    isi = np.diff(t)

    def s(a, b):
        return surprise(b - a + 1, t[b] - t[a], rate)

    out = []
    i = 0
    while i < n - 2:
        if not (isi[i] < half and isi[i + 1] < half):
            i += 1
            continue
        a, b = i, i + 2
        best = s(a, b)
        j, misses = b, 0
        while j + 1 < n and misses < max_extend:
            j += 1
            v = s(a, j)
            if v > best:
                best, b, misses = v, j, 0
            else:
                misses += 1
        while b - a + 1 > max(min_spikes, 2):
            v = s(a + 1, b)
            if v > best:
                best, a = v, a + 1
            else:
                break
        if best >= min_surprise and b - a + 1 >= min_spikes:
            out.append((a, b, best))
            i = b + 1
        else:
            i += 1
    return out
