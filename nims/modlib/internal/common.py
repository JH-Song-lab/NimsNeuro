"""Helpers shared by blocks of several categories (private module: not a block)."""
from __future__ import annotations

import numpy as np


def per_channel(data: np.ndarray, fn, rows=None) -> np.ndarray:
    """float32 array with fn applied to each row (float64 work, one channel at a time keeps peak
    memory at one channel of work arrays)."""
    rows = range(data.shape[0]) if rows is None else rows
    out = [np.asarray(fn(np.asarray(data[i], np.float64)), np.float32) for i in rows]
    return np.stack(out) if out else np.zeros((0, data.shape[1]), np.float32)


def on_finite_runs(row: np.ndarray, fn, min_len: int = 2, dtype=np.float64) -> np.ndarray:
    """fn applied to each stretch of a row without NaN / inf on its own (a filter or FFT over one NaN would turn the
    whole row into NaN); samples that are not numbers stay NaN, as do stretches shorter than `min_len`. fn takes and
    returns a 1-D array of the stretch's length (`dtype`, e.g. complex). A row with numbers only is one call."""
    ok = np.isfinite(row)
    if ok.all():
        return np.asarray(fn(row), dtype)
    out = np.full(len(row), np.nan, dtype)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(np.int8), [0]])))
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a >= min_len:
            out[a:b] = fn(row[a:b])
    return out
