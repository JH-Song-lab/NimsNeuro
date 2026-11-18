"""Feature: shape of a unit's mean waveform (template), as in SpikeInterface template_metrics / CellExplorer.

template_metrics(template, fs, pre) measures, on the template interpolated UPSAMPLE times finer:

    polarity              "negative" (the largest deflection is a trough, the usual extracellular spike) or
                          "positive" (an inverted spike: measured on the flipped template, values signed back)
    trough_uv, peak_uv    the main deflection and the largest opposite one after it (µV, with their sign)
    p2p_uv                peak − trough
    trough_to_peak_ms     time from the trough to that peak (narrow / wide spikes)
    half_width_ms         width of the trough at half its depth
    peak_trough_ratio     |peak| / |trough|
    repolarization_slope  µV/ms, straight-line fit from the trough to where the template is back at 0 (or the peak)
    recovery_slope        µV/ms, straight-line fit over RECOVERY_MS after the peak
    marks                 the times / levels above, for drawing (trough, peak, half-width line)
A value that cannot be measured (the trough at the edge of the snippet, no return to half depth, …) is NaN.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

UPSAMPLE = 10
RECOVERY_MS = 0.7
AUTO, NEGATIVE, POSITIVE = "Auto", "Negative (trough first)", "Positive (peak first)"
POLARITIES = [AUTO, NEGATIVE, POSITIVE]
NAN = float("nan")


def _slope(t_ms: np.ndarray, v: np.ndarray) -> float:
    if len(t_ms) < 2 or np.ptp(t_ms) <= 0:
        return NAN
    return float(np.polyfit(t_ms, v, 1)[0])


def _crossing(t, v, i0, step, level) -> float:
    """Time where v crosses `level` walking from sample i0 in direction step (NaN: never)."""
    i = i0
    n = len(v)
    while 0 <= i + step < n:
        a, b = v[i], v[i + step]
        if (a - level) * (b - level) <= 0 and a != b:
            return float(t[i] + (level - a) / (b - a) * (t[i + step] - t[i]))
        i += step
    return NAN


def template_metrics(template: np.ndarray, fs: float, pre: int, polarity: str = AUTO) -> dict:
    """Shape metrics of one mean waveform (see the module docstring)."""
    v0 = np.asarray(template, np.float64)
    n = len(v0)
    out = {k: NAN for k in ("trough_uv", "peak_uv", "p2p_uv", "trough_to_peak_ms", "half_width_ms",
                            "peak_trough_ratio", "repolarization_slope", "recovery_slope")}
    out["polarity"] = ""
    out["marks"] = {}
    if n < 4 or not np.isfinite(v0).all() or np.ptp(v0) <= 0:
        return out
    t0 = (np.arange(n) - pre) / fs * 1000.0                      # ms, 0 at the detection point
    t = np.linspace(t0[0], t0[-1], (n - 1) * UPSAMPLE + 1)
    v = CubicSpline(t0, v0)(t)
    if polarity == AUTO:
        sign = -1.0 if abs(v.max()) > abs(v.min()) else 1.0
    else:
        sign = -1.0 if polarity == POSITIVE else 1.0
    w = v * sign                                                  # the main deflection is now a trough
    out["polarity"] = "negative" if sign > 0 else "positive"
    tr = int(np.argmin(w))
    if tr == 0 or tr == len(w) - 1:
        return out
    pk = tr + int(np.argmax(w[tr:]))
    trough, peak = float(w[tr]), float(w[pk])
    out["trough_uv"], out["peak_uv"] = trough * sign, peak * sign
    out["p2p_uv"] = abs(peak - trough)
    out["trough_to_peak_ms"] = float(t[pk] - t[tr]) if pk > tr else NAN
    out["peak_trough_ratio"] = abs(peak) / abs(trough) if trough != 0 else NAN
    half = trough / 2
    left, right = _crossing(t, w, tr, -1, half), _crossing(t, w, tr, 1, half)
    out["half_width_ms"] = right - left if np.isfinite(left) and np.isfinite(right) else NAN
    back = _crossing(t, w, tr, 1, 0.0)
    end = np.searchsorted(t, back) if np.isfinite(back) else pk
    end = max(tr + 2, min(int(end), pk if pk > tr else len(w) - 1))
    out["repolarization_slope"] = _slope(t[tr:end + 1], w[tr:end + 1] * sign)
    rec = (t >= t[pk]) & (t <= t[pk] + RECOVERY_MS)
    out["recovery_slope"] = _slope(t[rec], w[rec] * sign) if pk > tr else NAN
    out["marks"] = {"t": t, "v": v, "trough": (float(t[tr]), float(v[tr])), "peak": (float(t[pk]), float(v[pk])),
                    "half": (left, right, half * sign)}
    return out
