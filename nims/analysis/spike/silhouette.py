"""Feature: exact silhouette per spike (Rousseeuw 1987) without building the n x n distance matrix.

For every spike: a = mean distance to the other spikes of its cluster, b = smallest mean distance to
the spikes of another cluster, s = (b - a) / max(a, b); spikes alone in their cluster get 0 (the
scikit-learn convention, so values match sklearn.metrics.silhouette_samples).

With numba (optional, `pip install numba`) the distances are summed on the fly on every core: no
memory traffic, so 30 000 spikes take a fraction of a second instead of ~8 s. Without numba the
scikit-learn function is used (same values, slower).

`cluster_silhouettes` gives the mean per cluster and remembers results by content, so the Spike
Viewer window (shown channel, on demand) and the block (all channels) never compute one twice.
"""
from __future__ import annotations

import hashlib
import importlib.util
import threading
from collections import OrderedDict

import numpy as np

HAS_NUMBA = importlib.util.find_spec("numba") is not None
_kernel = None
_kernel_lock = threading.Lock()


def _numba_kernel():
    """Compile (or load from numba's disk cache) the kernel on first use: importing numba costs memory,
    so processes that never compute silhouettes (e.g. clustering workers) do not load it."""
    global _kernel
    with _kernel_lock:
        if _kernel is None:
            import numba

            @numba.njit(parallel=True, nogil=True, cache=True)
            def kernel(X, lab, counts):  # pragma: no cover - compiled
                n, d = X.shape
                K = counts.shape[0]
                out = np.empty(n)
                for i in numba.prange(n):
                    sums = np.zeros(K)
                    for j in range(n):
                        s = 0.0
                        for t in range(d):
                            diff = X[i, t] - X[j, t]
                            s += diff * diff
                        sums[lab[j]] += np.sqrt(s)
                    own = lab[i]
                    if counts[own] <= 1:
                        out[i] = 0.0
                        continue
                    a = sums[own] / (counts[own] - 1)
                    b = np.inf
                    for k in range(K):
                        if k != own and counts[k] > 0:
                            v = sums[k] / counts[k]
                            if v < b:
                                b = v
                    m = max(a, b)
                    out[i] = 0.0 if m == 0.0 else (b - a) / m
                return out

            _kernel = kernel
    return _kernel


def silhouette_per_spike(features, labels) -> np.ndarray:
    """Silhouette of every spike; NaN when it is undefined (one cluster, or one spike per cluster)."""
    X = np.ascontiguousarray(features, dtype=np.float64)
    labels = np.asarray(labels)
    uniq, lab = np.unique(labels, return_inverse=True)
    if len(uniq) < 2 or len(uniq) > len(labels) - 1:
        return np.full(len(labels), float("nan"))
    if HAS_NUMBA:
        counts = np.bincount(lab, minlength=len(uniq)).astype(np.float64)
        return _numba_kernel()(X, lab.astype(np.int64), counts)
    from sklearn.metrics import silhouette_samples
    return silhouette_samples(X, labels)


# per-cluster means, remembered by content ----------------------------------------------------------
_CACHE: OrderedDict = OrderedDict()
_CACHE_SIZE = 4096
_lock = threading.Lock()


def _digest(features, labels) -> str:
    h = hashlib.blake2b(digest_size=16)
    f = np.ascontiguousarray(features, dtype=np.float64)
    h.update(str(f.shape).encode())
    h.update(f.tobytes())
    h.update(np.ascontiguousarray(labels, dtype=np.int64).tobytes())
    return h.hexdigest()


def known_silhouettes(features, labels) -> dict | None:
    """Per-cluster means if they were computed before (no work), else None."""
    with _lock:
        hit = _CACHE.get(_digest(features, labels))
    return None if hit is None else dict(hit)


def remember_silhouettes(features, labels, values: dict):
    """Store per-cluster means computed elsewhere (e.g. in a worker process)."""
    key = _digest(features, labels)
    with _lock:
        _CACHE[key] = {int(k): (None if v is None else float(v)) for k, v in values.items()}
        _CACHE.move_to_end(key)
        while len(_CACHE) > _CACHE_SIZE:
            _CACHE.popitem(last=False)


def cluster_silhouettes(features, labels) -> dict:
    """{cluster label: mean silhouette of its spikes (NaN if undefined)} for one channel."""
    labels = np.asarray(labels)
    known = known_silhouettes(features, labels)
    if known is not None:
        return known
    sil = silhouette_per_spike(features, labels)
    out = {}
    for k in sorted(set(labels.tolist())):
        m = labels == k
        out[int(k)] = float(np.nanmean(sil[m])) if m.any() and not np.all(np.isnan(sil[m])) else float("nan")
    remember_silhouettes(features, labels, out)
    return out
