"""Feature: ISI histogram and auto / cross-correlograms of spike trains (unit quality checks).

    isi_histogram(t, bin_ms=0.5, max_ms=50)               -> (bin left edges ms, counts)
    correlogram(t1, t2=None, bin_ms=1, window_ms=50)      -> (bin centres ms, counts); t2=None: autocorrelogram
                                                             (the zero-lag self pairs are left out)
Times in seconds. A clean single unit has (almost) no ISIs and no autocorrelogram counts inside the
refractory period (~1–2 ms); two pieces of one unit show a cross-correlogram dip at 0 like an autocorrelogram.
"""
from __future__ import annotations

import numpy as np


def isi_histogram(t, bin_ms: float = 0.5, max_ms: float = 50.0):
    t = np.sort(np.asarray(t, float))
    edges = np.arange(0.0, max_ms + bin_ms, bin_ms)
    if len(t) < 2:
        return edges[:-1], np.zeros(len(edges) - 1, int)
    counts, _ = np.histogram(np.diff(t) * 1000.0, bins=edges)
    return edges[:-1], counts


def correlogram(t1, t2=None, bin_ms: float = 1.0, window_ms: float = 50.0):
    """Counts of t2 - t1 lags within ±window_ms (auto when t2 is None)."""
    a = np.sort(np.asarray(t1, float))
    auto = t2 is None
    b = a if auto else np.sort(np.asarray(t2, float))
    w = window_ms / 1000.0
    n_bins = int(round(2 * window_ms / bin_ms))
    edges = np.linspace(-window_ms, window_ms, n_bins + 1)
    if len(a) == 0 or len(b) == 0:
        return (edges[:-1] + edges[1:]) / 2, np.zeros(n_bins, int)
    lo = np.searchsorted(b, a - w, side="left")
    hi = np.searchsorted(b, a + w, side="right")
    total = int((hi - lo).sum())
    lags = np.empty(total)
    pos = 0
    for i in np.flatnonzero(hi > lo):     # loops over spikes, vectorised over each one's neighbours
        seg = b[lo[i]:hi[i]] - a[i]
        if auto and lo[i] <= i < hi[i]:   # the spike with itself (another spike at the same time is a real pair)
            seg = np.delete(seg, i - lo[i])
        lags[pos:pos + len(seg)] = seg
        pos += len(seg)
    lags = lags[:pos] * 1000.0
    counts, _ = np.histogram(lags, bins=edges)
    return (edges[:-1] + edges[1:]) / 2, counts
