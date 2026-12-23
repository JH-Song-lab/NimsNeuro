"""Feature: how alike two units' mean waveforms (templates) are — to find the same neuron again in another recording,
or two clusters that are one neuron split in two.

compare_templates(a, b, max_shift) → dict:
    correlation   Pearson correlation of the two templates at the best shift (−1 … 1; 1 = the same shape)
    lag           that shift in samples (b moved right by `lag` matches a best); within ± max_shift
    rms_diff      RMS of the difference at that shift (µV): the same shape but another size still differs here
    p2p_ratio     peak to peak of a / peak to peak of b (1 = the same size)
Only the overlapping part of the two snippets counts at a shift (at least half of them); NaN samples (a template
put on another time grid) are left out.
"""
from __future__ import annotations

import numpy as np

NAN = float("nan")


def _corr(x: np.ndarray, y: np.ndarray) -> float:
    x, y = x - x.mean(), y - y.mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > 0 else NAN


def compare_templates(a: np.ndarray, b: np.ndarray, max_shift: int = 0) -> dict:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    best = (NAN, 0, NAN)
    for lag in range(-max_shift, max_shift + 1):
        if lag >= 0:
            xa, xb = a[lag:], b[:n - lag]
        else:
            xa, xb = a[:n + lag], b[-lag:]
        ok = np.isfinite(xa) & np.isfinite(xb)          # templates put on another time grid have NaN ends
        xa, xb = xa[ok], xb[ok]
        if len(xa) < max(2, n // 2):
            continue
        r = _corr(xa, xb)
        if np.isfinite(r) and not (np.isfinite(best[0]) and r <= best[0]):
            best = (r, lag, float(np.sqrt(np.mean((xa - xb) ** 2))))
    pa = float(np.nanmax(a) - np.nanmin(a)) if np.isfinite(a).any() else 0.0
    pb = float(np.nanmax(b) - np.nanmin(b)) if np.isfinite(b).any() else 0.0
    return {"correlation": best[0], "lag": int(best[1]), "rms_diff": best[2],
            "p2p_ratio": pa / pb if pb > 0 else NAN}
