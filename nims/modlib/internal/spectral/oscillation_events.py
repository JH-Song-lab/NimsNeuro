"""Feature: oscillation events — stretches where the amplitude of a frequency band rises well above its usual level
(hippocampal ripples, sleep spindles, beta bursts …).

    find_events(env_z, fs, detect, edge, min_ms, max_ms, gap_ms) -> [(start, peak, end)] sample indices
        env_z: the band's amplitude envelope in SDs above its mean. An event is where env_z goes above `detect`; it
        reaches back and forward to where env_z falls under `edge`; events closer than `gap_ms` are joined, and
        those shorter than `min_ms` or longer than `max_ms` (0 = no limit) are dropped. peak = the envelope's
        largest sample inside.
    cycles_and_frequency(filtered, fs) -> (cycles, frequency in Hz) of a band-passed stretch, from its zero
        crossings (two per cycle).
"""
from __future__ import annotations

import numpy as np


def _runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def find_events(env_z: np.ndarray, fs: float, detect: float, edge: float, min_ms: float, max_ms: float,
                gap_ms: float) -> list[tuple[int, int, int]]:
    e = np.asarray(env_z, float)
    above_edge = np.nan_to_num(e, nan=-np.inf) > min(edge, detect)
    starts, ends = _runs(above_edge)
    found = []
    for a, b in zip(starts, ends):                        # [a, b): above the edge level
        if np.nanmax(e[a:b]) > detect:
            found.append([a, b])
    gap = gap_ms / 1000.0 * fs
    joined: list[list[int]] = []
    for a, b in found:   # joined only over clean samples: never across a bad interval / stretch edge (NaN)
        if joined and a - joined[-1][1] < gap and np.isfinite(e[joined[-1][1]:a]).all():
            joined[-1][1] = b
        else:
            joined.append([a, b])
    out = []
    for a, b in joined:
        dur = (b - a) / fs * 1000.0
        if dur < min_ms or (max_ms > 0 and dur > max_ms):
            continue
        out.append((int(a), int(a + np.nanargmax(e[a:b])), int(b)))
    return out


def cycles_and_frequency(filtered: np.ndarray, fs: float) -> tuple[float, float]:
    y = np.asarray(filtered, float)
    if len(y) < 3:
        return 0.0, float("nan")
    s = np.signbit(y)
    crossings = np.flatnonzero(s[1:] != s[:-1])
    cycles = len(crossings) / 2.0
    if len(crossings) < 2:
        return cycles, float("nan")
    span = (crossings[-1] - crossings[0]) / fs
    return cycles, float((len(crossings) - 1) / 2.0 / span) if span > 0 else float("nan")
