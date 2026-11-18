"""Helpers shared by blocks of several categories (private module: not a block)."""
from __future__ import annotations

import numpy as np


def per_channel(data: np.ndarray, fn, rows=None) -> np.ndarray:
    """float32 array with fn applied to each row (float64 work, one channel at a time keeps peak
    memory at one channel of work arrays)."""
    rows = range(data.shape[0]) if rows is None else rows
    out = [np.asarray(fn(np.asarray(data[i], np.float64)), np.float32) for i in rows]
    return np.stack(out) if out else np.zeros((0, data.shape[1]), np.float32)
