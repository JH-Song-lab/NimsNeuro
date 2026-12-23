"""Feature: per-unit quality metrics next to isolation distance / L-ratio (quality.py) — presence ratio, amplitude
cutoff and d′ (d-prime), as in SpikeInterface quality metrics / the Allen Institute ecephys pipeline.

  presence_ratio(times, start, stop)  share of the recording's time bins (60 s, or a tenth of a shorter
                                      recording) that hold at least one spike of the unit: 1 = fires the whole
                                      time, low = drifted in / out or lost.
  amplitude_cutoff(amplitudes)        estimated share of the unit's spikes missed because they were below the
                                      detection threshold (Hill et al. 2011): the amplitude histogram is
                                      smoothed and its cut-off lower tail mirrored onto the upper one;
                                      0 … 0.5 (0.5 = the histogram is cut at its peak). Needs MIN_AMPLITUDES spikes.
  d_prime(features, labels, k)        how far the unit sits from the other spikes of its channel along the best
                                      separating direction (linear discriminant): (mean_in − mean_out) / pooled SD;
                                      higher = better separated.
All return None when they cannot be computed (too few spikes, no other spikes, no features).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

PRESENCE_BIN_S = 60.0
MIN_PRESENCE_BINS = 10
MIN_AMPLITUDES = 50
AMP_BINS = 100
AMP_SMOOTH = 3.0


def presence_ratio(times: np.ndarray, start: float, stop: float) -> float | None:
    """Share of time bins with at least one spike (bins of 60 s, or a tenth of a shorter recording)."""
    span = float(stop - start)
    if span <= 0 or len(times) == 0:
        return None if span <= 0 else 0.0
    width = min(PRESENCE_BIN_S, span / MIN_PRESENCE_BINS)
    n_bins = max(1, int(round(span / width)))
    counts, _ = np.histogram(np.asarray(times, float), bins=n_bins, range=(start, stop))
    return float(np.mean(counts > 0))


def amplitude_cutoff(amplitudes: np.ndarray) -> float | None:
    """Estimated fraction of spikes missed below the detection threshold (0 … 0.5); None with too few spikes."""
    a = np.asarray(amplitudes, float)
    a = a[np.isfinite(a)]
    if len(a) < MIN_AMPLITUDES or np.ptp(a) <= 0:
        return None
    pdf, edges = np.histogram(a, bins=AMP_BINS, density=True)
    pdf = gaussian_filter1d(pdf, AMP_SMOOTH)
    step = edges[1] - edges[0]
    peak = int(np.argmax(pdf))
    # the bin above the peak where the density falls back to the height of the lowest bin (the cut-off edge)
    mirror = peak + int(np.argmin(np.abs(pdf[peak:] - pdf[0])))
    return float(min(np.sum(pdf[mirror:]) * step, 0.5))


def d_prime(features: np.ndarray, labels: np.ndarray, k: int) -> float | None:
    """Linear-discriminant separation of unit k from the other spikes (Hill et al. 2011)."""
    f = np.asarray(features, float)
    if f.ndim != 2 or f.shape[1] == 0:
        return None
    inside, outside = f[labels == k], f[labels != k]
    if len(inside) < 2 or len(outside) < 2:
        return None
    mu_in, mu_out = inside.mean(axis=0), outside.mean(axis=0)
    within = np.atleast_2d(np.cov(inside, rowvar=False)) + np.atleast_2d(np.cov(outside, rowvar=False))
    w = np.linalg.pinv(within) @ (mu_in - mu_out)
    if not np.any(w):
        return None
    p_in, p_out = inside @ w, outside @ w
    pooled = np.sqrt(0.5 * (p_in.var(ddof=1) + p_out.var(ddof=1)))
    return float((p_in.mean() - p_out.mean()) / pooled) if pooled > 0 else None
