"""Feature: Granger causality between two signals — does the past of B help predict A beyond A's own past?
Bivariate vector autoregressive (VAR) model fitted by least squares; Geweke (1982) for the spectral form.

    fit = fit_pair(segments, order)    segments: list of (2, n) arrays (clean stretches; each z-scored on its own),
                                       lags never reach across stretches
    order_by_bic(segments, max_order)  the model order (1 … max) with the lowest Bayesian information criterion
    time_domain(fit)                   per direction: GC = ln(residual variance of A from A's past /
                                       from A's and B's past) (0 = B adds nothing), F statistic and p-value
    spectral(fit, freqs, fs)           per direction, GC per frequency (Geweke): ln(S_aa(f) / the part of S_aa(f)
                                       not explained by B's innovations); 0 = none; its mean over all
                                       frequencies is the time-domain GC
Index 0 = A, 1 = B; "1→0" = B → A. GC says which signal's past predicts the other's — not that one drives the other
(a common input with different delays, or filtering, also gives GC).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import f as f_dist


@dataclass
class PairFit:
    order: int
    coefs: np.ndarray            # (order, 2, 2): x_t = Σ_k coefs[k] @ x_{t-k-1} + e_t
    sigma: np.ndarray            # (2, 2) residual covariance of the full model
    rss_full: np.ndarray         # (2,) residual sum of squares of each signal, full model
    rss_own: np.ndarray          # (2,) residual sum of squares of each signal from its own past only
    n_obs: int


def _design(seg: np.ndarray, order: int):
    """Targets (n − order, 2) and lagged predictors (n − order, 2·order): [x_{t-1}, x_{t-2}, …] (both signals)."""
    n = seg.shape[1]
    y = seg[:, order:].T
    z = np.hstack([seg[:, order - k - 1:n - k - 1].T for k in range(order)])
    return y, z


def _stack(segments, order: int):
    ys, zs = [], []
    for seg in segments:
        if seg.shape[1] > order + 1:
            y, z = _design(seg, order)
            ys.append(y)
            zs.append(z)
    if not ys:
        raise ValueError(f"no clean stretch is longer than the model order ({order} samples)")
    return np.vstack(ys), np.vstack(zs)


def fit_pair(segments, order: int) -> PairFit:
    y, z = _stack(segments, order)
    n = len(y)
    if n <= 4 * order + 2:
        raise ValueError(f"too few samples ({n}) for a model of order {order}")
    beta, *_ = np.linalg.lstsq(z, y, rcond=None)                 # (2·order, 2)
    resid = y - z @ beta
    sigma = resid.T @ resid / (n - 2 * order)
    coefs = beta.T.reshape(2, order, 2).transpose(1, 0, 2)       # [k][target][source]
    own = np.zeros(2)
    for i in range(2):
        cols = [2 * k + i for k in range(order)]                 # only signal i's own lags
        b, *_ = np.linalg.lstsq(z[:, cols], y[:, i], rcond=None)
        own[i] = float(np.sum((y[:, i] - z[:, cols] @ b) ** 2))
    return PairFit(order=order, coefs=coefs, sigma=sigma, rss_full=np.sum(resid ** 2, axis=0), rss_own=own, n_obs=n)


def order_by_bic(segments, max_order: int) -> int:
    best, best_bic = 1, np.inf
    for p in range(1, max_order + 1):
        try:
            y, z = _stack(segments, p)
        except ValueError:
            break
        n = len(y)
        if n <= 4 * p + 2:
            break
        beta, *_ = np.linalg.lstsq(z, y, rcond=None)
        resid = y - z @ beta
        det = np.linalg.det(resid.T @ resid / n)
        if det <= 0:
            continue
        bic = np.log(det) + np.log(n) * 4 * p / n
        if bic < best_bic:
            best, best_bic = p, bic
    return best


def time_domain(fit: PairFit) -> dict:
    """{"1→0": (gc, F, p), "0→1": (gc, F, p)}."""
    out = {}
    p, n = fit.order, fit.n_obs
    df2 = n - 2 * p
    for target, source in ((0, 1), (1, 0)):
        full, own = fit.rss_full[target], fit.rss_own[target]
        gc = float(np.log(own / full)) if full > 0 and own > 0 else float("nan")
        F = ((own - full) / p) / (full / df2) if full > 0 and df2 > 0 else float("nan")
        pv = float(f_dist.sf(F, p, df2)) if np.isfinite(F) else float("nan")
        out[f"{source}→{target}"] = (gc, float(F), pv)
    return out


def spectral(fit: PairFit, freqs: np.ndarray, fs: float) -> dict:
    """{"1→0": GC(f), "0→1": GC(f)} (Geweke 1982)."""
    s = fit.sigma
    k = np.arange(1, fit.order + 1)
    out = {"1→0": np.zeros(len(freqs)), "0→1": np.zeros(len(freqs))}
    for j, f in enumerate(freqs):
        e = np.exp(-2j * np.pi * f * k / fs)
        a = np.eye(2, dtype=complex) - np.tensordot(e, fit.coefs, axes=(0, 0))
        h = np.linalg.inv(a)
        spec = h @ s @ h.conj().T
        s00, s11 = spec[0, 0].real, spec[1, 1].real
        rest0 = s00 - (s[1, 1] - s[0, 1] ** 2 / s[0, 0]) * abs(h[0, 1]) ** 2
        rest1 = s11 - (s[0, 0] - s[0, 1] ** 2 / s[1, 1]) * abs(h[1, 0]) ** 2
        out["1→0"][j] = np.log(s00 / rest0) if rest0 > 0 else np.nan
        out["0→1"][j] = np.log(s11 / rest1) if rest1 > 0 else np.nan
    return out
