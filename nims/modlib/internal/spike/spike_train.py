"""Feature: spike-train statistics of one unit — firing rate over time, ISI histogram, correlograms.

    recording_span(x)                                   -> (start, end) s of the recording the spikes come from
    rate_histogram(t, start, end, bin_s, bad=[])        -> (bin edges s, counts, good seconds per bin)
    smooth_rate(rate, bin_s, kind, width_s)             -> smoothed rate (Gaussian σ / moving-average width)
    isi_counts(t, bin_ms, max_ms, bad=[])               -> (bin edges ms, counts, every ISI in ms)
    centred_correlogram(t1, t2, bin_ms, window_ms)      -> (bin edges ms, counts); t2=None: autocorrelogram
    count_within(t1, t2, ms)                            -> number of t2 - t1 lags with |lag| < ms

Times in seconds. Bad intervals ([[a, b], ...]) are left out: a rate bin counts only its good time (NaN when
it is all bad), an ISI that spans a bad interval is dropped. ISIs are rounded to 1 ns, so a train at exactly
100 Hz lands in the 10 ms bin whatever the floating point noise. Correlograms use nims.modlib.internal.spike.
correlogram.correlogram with bins centred on 0 (one bin straddles zero lag), so lags of whole bins sit in
the middle of a bin.
"""
from __future__ import annotations

import numpy as np

from nims.modlib.internal.spike.correlogram import correlogram

MAX_BINS = 1_000_000


def recording_span(x) -> tuple[float, float]:
    """(start, end) in s: the spikes' t0 to t0 + the recording length (Spike Detection stores it), else up to
    the last spike."""
    t0 = float(getattr(x, "t0", 0.0) or 0.0)
    dur = (getattr(x, "detection", None) or {}).get("duration_s")
    if dur:
        return t0, t0 + float(dur)
    if not x.n_spikes:
        return t0, t0
    return t0, max(t0, float(x.peak_times.max()) + 1.0 / float(x.fs))


def _merged(bad) -> list[tuple[float, float]]:
    """Bad intervals merged where they overlap (so no time is taken off twice)."""
    out: list[list[float]] = []
    for a, b in sorted((float(a), float(b)) for a, b in bad or [] if b > a):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def _good_time(edges: np.ndarray, bad) -> np.ndarray:
    good = np.diff(edges)
    for a, b in _merged(bad):
        overlap = np.clip(np.minimum(edges[1:], b) - np.maximum(edges[:-1], a), 0.0, None)
        good = good - overlap
    return np.clip(good, 0.0, None)


def _in_bad(t: np.ndarray, bad) -> np.ndarray:
    m = np.zeros(len(t), bool)
    for a, b in bad or []:
        m |= (t >= a) & (t < b)
    return m


def rate_histogram(t, start: float, end: float, bin_s: float, bad=()):
    """Spike counts in bins of `bin_s` from `start` to `end` (the last bin may be shorter) and each bin's good
    time (its length minus any bad interval). Spikes inside bad intervals are not counted."""
    if bin_s <= 0:
        raise ValueError("the bin size must be > 0")
    span = float(end) - float(start)
    if span <= 0:
        raise ValueError("the time range is empty")
    n = int(np.ceil(span / bin_s - 1e-9))
    if n > MAX_BINS:
        raise ValueError(f"{n} bins is too many; use a larger bin size")
    rel_edges = np.round(np.minimum(np.arange(n + 1) * float(bin_s), span), 9)
    t = np.asarray(t, float)
    t = t[~_in_bad(t, bad)] if bad else t
    rel = np.round(t - float(start), 9)
    rel = rel[(rel >= 0) & (rel <= span)]
    counts = np.histogram(rel, rel_edges)[0]
    edges = float(start) + rel_edges
    return edges, counts, _good_time(edges, bad)


def smooth_rate(rate: np.ndarray, bin_s: float, kind: str = "none", width_s: float = 0.0) -> np.ndarray:
    """Smoothed copy of `rate` (NaN bins are skipped and stay NaN). kind: "Gaussian" (σ = width) or
    "moving average" (window = width); "none" or a width under one bin returns the rate unchanged."""
    rate = np.asarray(rate, float)
    kind = str(kind).lower()
    if kind == "none" or width_s <= 0 or bin_s <= 0 or len(rate) == 0:
        return rate.copy()
    w = width_s / bin_s
    if kind.startswith("gauss"):
        half = int(np.ceil(4 * w))
        x = np.arange(-half, half + 1)
        k = np.exp(-0.5 * (x / w) ** 2)
    else:
        n = max(1, int(round(w)))
        k = np.ones(n)
    if len(k) <= 1:
        return rate.copy()
    valid = np.isfinite(rate)
    num = np.convolve(np.where(valid, rate, 0.0), k, mode="full")
    den = np.convolve(valid.astype(float), k, mode="full")
    off = (len(k) - 1) // 2
    num, den = num[off:off + len(rate)], den[off:off + len(rate)]
    out = np.full(len(rate), np.nan)
    ok = valid & (den > 1e-12)
    out[ok] = num[ok] / den[ok]
    return out


def isi_edges(bin_ms: float, max_ms: float) -> np.ndarray:
    if bin_ms <= 0:
        raise ValueError("the bin size must be > 0 ms")
    if max_ms <= 0:
        raise ValueError("the longest interval must be > 0 ms")
    n = int(np.ceil(max_ms / bin_ms - 1e-9))
    if n > MAX_BINS:
        raise ValueError(f"{n} bins is too many; use a larger bin size")
    return np.round(np.arange(n + 1) * float(bin_ms), 9)


def isi_counts(t, bin_ms: float = 0.5, max_ms: float = 50.0, bad=()):
    """(bin edges ms, counts per bin, every ISI in ms). ISIs longer than the last edge are not counted (but
    are in the returned list); ISIs spanning a bad interval are dropped."""
    edges = isi_edges(bin_ms, max_ms)
    t = np.sort(np.asarray(t, float))
    if len(t) < 2:
        return edges, np.zeros(len(edges) - 1, int), np.zeros(0)
    a, b = t[:-1], t[1:]
    keep = np.ones(len(a), bool)
    for lo, hi in bad or []:
        keep &= ~((a < hi) & (b > lo))
    isi = np.round((b - a)[keep] * 1000.0, 6)
    return edges, np.histogram(isi, edges)[0], isi


def centred_edges(bin_ms: float, window_ms: float) -> tuple[float, int]:
    """(window actually used, number of bins): an odd number of bins, one centred on 0, covering ±window
    (the window grows by half a bin so the outer bins are whole)."""
    if bin_ms <= 0:
        raise ValueError("the bin size must be > 0 ms")
    if window_ms <= 0:
        raise ValueError("the window must be > 0 ms")
    half = max(0, int(np.floor(window_ms / bin_ms + 1e-9)))
    n = 2 * half + 1
    if n > MAX_BINS:
        raise ValueError(f"{n} bins is too many; use a larger bin size")
    return (half + 0.5) * float(bin_ms), n


def centred_correlogram(t1, t2=None, bin_ms: float = 1.0, window_ms: float = 50.0):
    """(bin edges ms, counts) of the lags t2 - t1 in bins centred on 0 (auto when t2 is None: the zero-lag
    self pairs are left out)."""
    w, n = centred_edges(bin_ms, window_ms)
    _, counts = correlogram(t1, t2, bin_ms=bin_ms, window_ms=w)
    edges = np.linspace(-w, w, n + 1)
    return edges, np.asarray(counts, int)


def count_within(t1, t2=None, ms: float = 1.5) -> int:
    """Pairs with |t2 - t1| < ms (auto when t2 is None: self pairs left out, each pair counted twice like in
    the autocorrelogram)."""
    a = np.sort(np.asarray(t1, float))
    b = a if t2 is None else np.sort(np.asarray(t2, float))
    if not len(a) or not len(b) or ms <= 0:
        return 0
    w = ms / 1000.0
    lo = np.searchsorted(b, a - w, side="right")
    hi = np.searchsorted(b, a + w, side="left")
    n = int(np.clip(hi - lo, 0, None).sum())
    if t2 is None:
        n -= len(a)
    return max(n, 0)
