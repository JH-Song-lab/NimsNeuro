"""Feature: entropy and complexity of a signal — how irregular / unpredictable it is, as single numbers (as in
antropy / NeuroKit2), written with numpy / scipy.

    sample_entropy(x, m, r)          −ln(A / B): B = pairs of length-m stretches that match within r (largest
                                     difference), A = those that still match at length m + 1. Higher = less
                                     regular. r is in the signal's units (usually 0.2 × SD). Counted with a k-d tree.
    permutation_entropy(x, order, delay)
                                     entropy of the order patterns of `order` samples `delay` apart, divided by
                                     log2(order!): 0 = always the same pattern, 1 = every pattern equally often.
    spectral_entropy(x, fs, f_lo, f_hi)
                                     entropy of the power spectrum (Welch) within f_lo … f_hi, divided by
                                     log2(number of frequencies): 0 = one pure tone, 1 = flat (white) spectrum.
    lempel_ziv(x)                    Lempel-Ziv (1976) complexity of the signal made binary at its median, times
                                     log2(n) / n: ~0 = periodic, ~1 = random.
    hjorth(x)                        (activity, mobility, complexity): variance; √(var(x′) / var(x)) (a mean
                                     frequency); mobility of x′ / mobility of x (1 = a pure sine, higher = more
                                     irregular shape). x′ is the first difference (per sample).

A signal holding NaN / inf gives NaN for every measure (not a value that looks normal); the block leaves such
samples out before measuring.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.signal import welch
from scipy.spatial import cKDTree

NAN = float("nan")


def _embed(x: np.ndarray, m: int, delay: int = 1) -> np.ndarray:
    n = len(x) - (m - 1) * delay
    return np.stack([x[i * delay:i * delay + n] for i in range(m)], axis=1)


def _pairs_within(points: np.ndarray, r: float) -> int:
    tree = cKDTree(points)
    return int((tree.count_neighbors(tree, r, p=np.inf) - len(points)) // 2)


def _finite(x) -> np.ndarray | None:
    """x as float64, or None when it holds NaN / inf."""
    x = np.asarray(x, np.float64)
    return x if np.isfinite(x).all() else None


def sample_entropy(x: np.ndarray, m: int = 2, r: float | None = None) -> float:
    x = _finite(x)
    if x is None or len(x) < m + 10:
        return NAN
    if r is None:
        r = 0.2 * float(np.std(x))
    if not r > 0:
        return NAN
    n = len(x) - m                    # templates of length m and m + 1 over the same start points
    b = _pairs_within(_embed(x, m)[:n], r)
    a = _pairs_within(_embed(x, m + 1), r)
    return float(-np.log(a / b)) if a > 0 and b > 0 else NAN


def permutation_entropy(x: np.ndarray, order: int = 3, delay: int = 1) -> float:
    x = _finite(x)
    if x is None or len(x) < (order - 1) * delay + 2:
        return NAN
    patterns = np.argsort(_embed(x, order, delay), axis=1, kind="stable")
    ids = (patterns * (order ** np.arange(order))).sum(axis=1)
    _, counts = np.unique(ids, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum() / np.log2(math.factorial(order)))


def spectral_entropy(x: np.ndarray, fs: float, f_lo: float = 0.0, f_hi: float | None = None,
                     segment_s: float = 2.0) -> float:
    x = _finite(x)
    if x is None or len(x) < 8:
        return NAN
    f, pxx = welch(x, fs=fs, nperseg=min(len(x), max(8, int(segment_s * fs))))
    hi = fs / 2 if f_hi is None or f_hi <= 0 else f_hi
    keep = (f >= f_lo) & (f <= hi)
    p = pxx[keep]
    if len(p) < 2 or p.sum() <= 0:
        return NAN
    p = p / p.sum()
    nz = p[p > 0]
    return float(-(nz * np.log2(nz)).sum() / np.log2(len(p)))


def lz76_phrases(s: list) -> int:
    """Number of Lempel-Ziv (1976) phrases of a sequence: each phrase is the shortest stretch starting where the
    last one ended that does not occur earlier (overlap allowed). A suffix automaton of what has been read so far
    is grown as the phrase grows, so the count takes linear time (the textbook loop takes quadratic time)."""
    n = len(s)
    nxt: list[dict] = [{}]
    link, length = [-1], [0]
    last = 0

    def extend(ch):
        nonlocal last
        cur = len(nxt)
        nxt.append({})
        length.append(length[last] + 1)
        link.append(0)
        p = last
        while p != -1 and ch not in nxt[p]:
            nxt[p][ch] = cur
            p = link[p]
        if p != -1:
            q = nxt[p][ch]
            if length[p] + 1 == length[q]:
                link[cur] = q
            else:
                clone = len(nxt)
                nxt.append(dict(nxt[q]))
                length.append(length[p] + 1)
                link.append(link[q])
                while p != -1 and nxt[p].get(ch) == q:
                    nxt[p][ch] = clone
                    p = link[p]
                link[q] = link[cur] = clone
        last = cur

    phrases, i, built = 0, 0, 0
    while i < n:
        state, size = 0, 0                       # state of s[i:i + size] in the automaton of s[:built]
        while i + size < n:
            while built < i + size:              # s[i:i + size + 1] must occur in s[:i + size]
                extend(s[built])
                built += 1
                while state and length[link[state]] >= size:   # a clone may now hold the current string
                    state = link[state]
            ch = s[i + size]
            if ch not in nxt[state]:
                break
            state = nxt[state][ch]
            size += 1
        phrases += 1
        i += size + 1
    return phrases


def lempel_ziv(x: np.ndarray) -> float:
    x = _finite(x)
    n = 0 if x is None else len(x)
    if n < 2:
        return NAN
    s = (x > np.median(x)).astype(np.int8).tolist()
    return float(lz76_phrases(s) * np.log2(n) / n)


def hjorth(x: np.ndarray) -> tuple[float, float, float]:
    x = _finite(x)
    if x is None or len(x) < 3:
        return NAN, NAN, NAN
    d1, d2 = np.diff(x), np.diff(x, 2)
    v0, v1, v2 = np.var(x), np.var(d1), np.var(d2)
    if v0 <= 0 or v1 <= 0:
        return float(v0), NAN, NAN
    mob = math.sqrt(v1 / v0)
    return float(v0), mob, math.sqrt(v2 / v1) / mob
