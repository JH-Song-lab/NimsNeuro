"""Channel spacing that keeps stacked traces apart (Signal view, Spike Detection, Artifact rejection)."""
from __future__ import annotations

import numpy as np

from nims.api import FileArray


def auto_spacing(data: np.ndarray) -> float:
    """A spacing that keeps typical traces apart: 10 × median robust std, rounded to 50 µV."""
    if data.size == 0:
        return 500.0
    # a recording still in its file: short parts spread over it, not every Nth sample of all of it
    sample = data.sample() if isinstance(data, FileArray) else data[:, :: max(1, data.shape[1] // 20000)]
    mad = np.median(np.abs(sample - np.median(sample, axis=1, keepdims=True)), axis=1) * 1.4826
    s = float(np.median(mad) * 10)
    return max(50.0, round(s / 50) * 50) if np.isfinite(s) and s > 0 else 500.0
