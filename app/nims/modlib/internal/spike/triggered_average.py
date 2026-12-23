"""Feature: spike-triggered average — the mean (± SEM) of a signal in a window around spike times.

    window_samples(before, after, fs)                 -> (n_pre, n) samples before the spike, window length
    window_starts(times, t0, fs, n_pre)               -> first sample of each window in the signal
    usable_windows(starts, n, n_samples, t0, fs, bad) -> (keep mask, n off the edges, n on bad intervals)
    triggered_average(data, rows, starts, n)          -> (mean, sem) (len(rows), n), float64
    peak_of(wave, t, polarity)                        -> (peak value, its time); NaN waves -> (nan, nan)

Spike times and the signal may use different sampling rates: each spike time (s) is turned into the
nearest sample of the signal (its own fs and t0), and the window is cut like the Epochs block does
(n_pre samples before that sample, n samples in all). The average is built in chunks of spikes (running
mean and variance, merged chunk by chunk), so millions of spikes never need a spikes × window array.
"""
from __future__ import annotations

import numpy as np

CHUNK_ELEMENTS = 2_000_000  # values gathered at once (channels × spikes × samples)
POLARITIES = ["abs", "max", "min"]


def window_samples(before: float, after: float, fs: float) -> tuple[int, int]:
    n_pre, n_post = int(round(float(before) * fs)), int(round(float(after) * fs))
    return n_pre, n_pre + n_post


def window_starts(times: np.ndarray, t0: float, fs: float, n_pre: int) -> np.ndarray:
    """First signal sample of the window of each spike time (s, same clock as the signal's t0)."""
    return np.round((np.asarray(times, np.float64) - float(t0)) * fs).astype(np.int64) - int(n_pre)


def usable_windows(starts: np.ndarray, n: int, n_samples: int, t0: float, fs: float,
                   bad_intervals=None) -> tuple[np.ndarray, int, int]:
    """Windows that fit in the signal and (when bad intervals are given) do not overlap one."""
    starts = np.asarray(starts, np.int64)
    fits = (starts >= 0) & (starts + n <= n_samples)
    keep = fits.copy()
    n_bad = 0
    if bad_intervals:
        t_a = t0 + starts / fs
        t_b = t_a + n / fs
        bad = np.zeros(len(starts), bool)
        for a, b in bad_intervals:
            bad |= (t_a < b) & (t_b > a)
        n_bad = int((bad & fits).sum())
        keep &= ~bad
    return keep, int((~fits).sum()), n_bad


def triggered_average(data: np.ndarray, rows, starts: np.ndarray, n: int,
                      chunk_elements: int = CHUNK_ELEMENTS) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard error over the windows data[rows, s:s + n] for s in `starts` (all must fit).

    Chunks of spikes are averaged on their own and merged (Chan et al.'s parallel variance), which is
    exact and numerically stable even for signals with a large offset. SEM is NaN with < 2 windows."""
    rows = np.asarray(rows, np.int64)
    starts = np.asarray(starts, np.int64)
    nr = len(rows)
    mean = np.zeros((nr, n))
    m2 = np.zeros((nr, n))
    count = 0
    if not nr or not n or not len(starts):
        return np.full((nr, n), np.nan), np.full((nr, n), np.nan)
    step = max(1, int(chunk_elements) // max(nr * n, 1))
    offsets = np.arange(n)
    for i in range(0, len(starts), step):
        s = starts[i:i + step]
        idx = s[:, None] + offsets[None, :]                                   # (c, n)
        block = np.asarray(data[rows[:, None, None], idx[None, :, :]], dtype=np.float64)  # (nr, c, n)
        c = len(s)
        c_mean = block.mean(axis=1)
        c_m2 = ((block - c_mean[:, None, :]) ** 2).sum(axis=1)
        total = count + c
        delta = c_mean - mean
        mean = mean + delta * (c / total)
        m2 = m2 + c_m2 + delta ** 2 * (count * c / total)
        count = total
    sem = np.sqrt(m2 / (count - 1) / count) if count > 1 else np.full((nr, n), np.nan)
    return mean, sem


def peak_of(wave: np.ndarray, t: np.ndarray, polarity: str = "abs") -> tuple[float, float]:
    """Peak of a wave: "max" most positive, "min" most negative, "abs" largest in size (sign kept)."""
    y = np.asarray(wave, np.float64)
    ok = np.isfinite(y)
    if not ok.any():
        return float("nan"), float("nan")
    key = y if polarity == "max" else (-y if polarity == "min" else np.abs(y))
    k = int(np.argmax(np.where(ok, key, -np.inf)))
    return float(y[k]), float(t[k])
