"""Feature: spectral parameterization (FOOOF / specparam, Donoghue et al. 2020, Nat Neurosci) — a power spectrum as an
aperiodic 1/f background plus Gaussian peaks (the oscillations), written out without the fooof library.

On log10 power within the fit range:
  1. a robust first aperiodic fit (fit, keep the points below it, fit again);
  2. peaks are found one by one in the flattened spectrum (spectrum − aperiodic): the highest point, if it is
     above `peak_threshold` × SD of what is left and above `min_peak_height`, becomes a Gaussian guess (width
     from its half-height points, kept within `peak_width_limits`, then refined by fitting that one Gaussian
     around it — so a guess made too narrow by noise does not leave shoulders that look like more peaks), which
     is taken away before the next one (up to `max_n_peaks`); guesses too close to the edge of the range or
     overlapping a higher one are dropped;
  3. the guesses are fitted together (least squares, bounded), taken away from the spectrum, and the aperiodic
     part is fitted again on what is left.

Aperiodic:  fixed   log10 P = offset − log10(f^exponent)
            knee    log10 P = offset − log10(knee + f^exponent)    (a bend at low frequencies)
Peaks:      centre frequency (Hz), power (log10 above the aperiodic fit), bandwidth (Hz, 2 × the Gaussian SD).
Goodness:   r² between the spectrum and the model, mean absolute error (log10 power).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import curve_fit

FIXED, KNEE = "Fixed (no knee)", "Knee"
AP_PERCENTILE = 0.025          # robust aperiodic fit: points at or below this percentile of the flattened spectrum
                               # (np.percentile takes 0–100: this is 0.025 %, not 2.5 %, as in FOOOF)
EDGE_SD = 1.0                  # a peak whose centre ± 1 SD leaves the range is dropped
OVERLAP_SD = 0.75              # two peaks closer than 0.75 SD: the lower one is dropped
CF_BOUND_SD = 1.5              # the fitted centre may move by up to 1.5 SD of the guess


@dataclass
class SpecparamFit:
    freqs: np.ndarray                          # the fitted frequencies
    log_power: np.ndarray                      # log10 of the spectrum there
    aperiodic: np.ndarray                      # offset, (knee,) exponent
    peaks: np.ndarray                          # (n, 3): centre Hz, power above aperiodic (log10), bandwidth Hz
    gaussians: np.ndarray                      # (n, 3): centre, height, SD as fitted
    model: np.ndarray                          # log10 power of the whole model
    ap_fit: np.ndarray                         # log10 power of the aperiodic part
    r_squared: float = float("nan")
    error: float = float("nan")
    knee: bool = False
    notes: list = field(default_factory=list)

    @property
    def offset(self) -> float:
        return float(self.aperiodic[0])

    @property
    def exponent(self) -> float:
        return float(self.aperiodic[-1])

    @property
    def knee_value(self) -> float:
        return float(self.aperiodic[1]) if self.knee else float("nan")


def ap_fixed(f, offset, exp):
    return offset - np.log10(f ** exp)


def ap_knee(f, offset, knee, exp):
    return offset - np.log10(knee + f ** exp)


def gaussians(f, *params):
    y = np.zeros_like(f, dtype=float)
    for cf, h, sd in zip(params[0::3], params[1::3], params[2::3]):
        y = y + h * np.exp(-((f - cf) ** 2) / (2 * sd ** 2))
    return y


def _fit_aperiodic(f, logp, knee: bool, guess=None):
    if guess is None:
        exp = abs((logp[-1] - logp[0]) / (np.log10(f[-1]) - np.log10(f[0]))) if f[-1] > f[0] else 1.0
        guess = [logp[0], 0.0, exp] if knee else [logp[0], exp]
    fn = ap_knee if knee else ap_fixed
    if knee:
        bounds = ([-np.inf, 0.0, -np.inf], [np.inf, np.inf, np.inf])
    else:
        bounds = (-np.inf, np.inf)
    try:
        params, _ = curve_fit(fn, f, logp, p0=guess, bounds=bounds, maxfev=5000)
    except (RuntimeError, ValueError):
        params = np.asarray(guess, float)
    return np.asarray(params, float), fn(f, *params)


def _robust_aperiodic(f, logp, knee: bool):
    p0, fit0 = _fit_aperiodic(f, logp, knee)
    flat = logp - fit0
    flat[flat < 0] = 0
    keep = flat <= np.percentile(flat, AP_PERCENTILE)
    if keep.sum() < len(p0) + 1:
        return p0, fit0
    p1, _ = _fit_aperiodic(f[keep], logp[keep], knee, guess=list(p0))
    return p1, (ap_knee if knee else ap_fixed)(f, *p1)


def _refine(f, rest, cf, h, sd, sd_lo, sd_hi):
    """One Gaussian fitted around a guess (± 3 SD): noise makes the half-height width too narrow, and a too narrow
    guess taken away leaves shoulders that would be found as extra peaks."""
    win = (f >= cf - 3 * max(sd, sd_lo)) & (f <= cf + 3 * max(sd, sd_lo))
    if win.sum() < 4:
        return cf, h, sd
    lo, hi = [cf - sd, 0.0, sd_lo], [cf + sd, np.inf, sd_hi]
    try:
        p, _ = curve_fit(gaussians, f[win], rest[win], p0=np.clip([cf, h, sd], np.add(lo, 1e-9), np.subtract(hi, 1e-9)),
                         bounds=(lo, hi), maxfev=2000)
        return float(p[0]), float(p[1]), float(p[2])
    except (RuntimeError, ValueError):
        return cf, h, sd


def _peak_guesses(f, flat, width_limits, max_n, min_height, threshold):
    sd_lo, sd_hi = width_limits[0] / 2, width_limits[1] / 2
    df = f[1] - f[0]
    rest = flat.copy()
    out = []
    while len(out) < max_n:
        i = int(np.argmax(rest))
        h = float(rest[i])
        if h <= threshold * np.std(rest) or h <= min_height:
            break
        half = h / 2
        left = i
        while left > 0 and rest[left] > half:
            left -= 1
        right = i
        while right < len(rest) - 1 and rest[right] > half:
            right += 1
        sides = [k for k in (i - left, right - i) if 0 < k < len(rest)]
        fwhm = 2 * min(sides) * df if sides else 2 * sd_lo * 2.3548
        sd = float(np.clip(fwhm / (2 * np.sqrt(2 * np.log(2))), sd_lo, sd_hi))
        cf, h, sd = _refine(f, rest, float(f[i]), h, sd, sd_lo, sd_hi)
        out.append([cf, h, sd])
        rest = rest - gaussians(f, cf, h, sd)
    # drop peaks at the edge of the range, then the lower of two overlapping ones
    out = [g for g in out if g[0] - EDGE_SD * g[2] >= f[0] and g[0] + EDGE_SD * g[2] <= f[-1]]
    out.sort(key=lambda g: g[0])
    keep = []
    for g in out:
        if keep and g[0] - OVERLAP_SD * g[2] < keep[-1][0] + OVERLAP_SD * keep[-1][2]:
            if g[1] > keep[-1][1]:
                keep[-1] = g
            continue
        keep.append(g)
    return keep, (sd_lo, sd_hi)


def _fit_peaks(f, flat, guesses, sd_limits):
    if not guesses:
        return np.zeros((0, 3))
    p0, lo, hi = [], [], []
    for cf, h, sd in guesses:
        p0 += [cf, h, sd]
        lo += [cf - CF_BOUND_SD * sd, 0.0, sd_limits[0]]
        hi += [cf + CF_BOUND_SD * sd, np.inf, sd_limits[1]]
    p0 = np.clip(p0, np.asarray(lo) + 1e-9, np.asarray(hi) - 1e-9)
    try:
        params, _ = curve_fit(gaussians, f, flat, p0=p0, bounds=(lo, hi), maxfev=5000)
    except (RuntimeError, ValueError):
        params = p0
    return np.asarray(params, float).reshape(-1, 3)


def fit_spectrum(freqs: np.ndarray, power: np.ndarray, f_range=(1.0, 50.0), aperiodic: str = FIXED,
                 peak_width_limits=(0.5, 12.0), max_n_peaks: int = 6, min_peak_height: float = 0.0,
                 peak_threshold: float = 2.0) -> SpecparamFit:
    """Parameterize one power spectrum (linear power); raises ValueError when too few usable points."""
    f = np.asarray(freqs, float)
    p = np.asarray(power, float)
    keep = (f >= f_range[0]) & (f <= f_range[1]) & (f > 0) & np.isfinite(p) & (p > 0)
    f, p = f[keep], p[keep]
    knee = aperiodic == KNEE
    if len(f) < 8:
        raise ValueError(f"fewer than 8 frequencies with power between {f_range[0]:g} and {f_range[1]:g} Hz")
    logp = np.log10(p)
    notes = []
    if peak_width_limits[0] < 2 * (f[1] - f[0]):
        notes.append(f"the narrowest peak width ({peak_width_limits[0]:g} Hz) is under twice the frequency "
                     f"step ({f[1] - f[0]:g} Hz)")
    ap, ap_fit = _robust_aperiodic(f, logp, knee)
    guesses, sd_limits = _peak_guesses(f, logp - ap_fit, peak_width_limits, max_n_peaks, min_peak_height,
                                       peak_threshold)
    g = _fit_peaks(f, logp - ap_fit, guesses, sd_limits)
    peak_fit = gaussians(f, *g.ravel()) if len(g) else np.zeros_like(f)
    ap, ap_fit = _fit_aperiodic(f, logp - peak_fit, knee, guess=list(ap))
    model = ap_fit + peak_fit
    peaks = []
    for cf, h, sd in g:
        i = int(np.argmin(np.abs(f - cf)))
        peaks.append([float(cf), float(model[i] - ap_fit[i]), float(2 * sd)])
    peaks = np.array(sorted(peaks), float).reshape(-1, 3)
    r = np.corrcoef(logp, model)[0, 1] if np.std(model) > 0 else np.nan
    return SpecparamFit(freqs=f, log_power=logp, aperiodic=ap, peaks=peaks, gaussians=g, model=model, ap_fit=ap_fit,
                        r_squared=float(r ** 2), error=float(np.mean(np.abs(logp - model))), knee=knee, notes=notes)
