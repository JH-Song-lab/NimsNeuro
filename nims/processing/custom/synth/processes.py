"""Random processes shared by the realistic signal kinds: slow fluctuations over time, coloured (1/f^a)
noise and smooth random fields over the probe."""
from __future__ import annotations

import numpy as np
from scipy.fft import next_fast_len
from scipy.ndimage import gaussian_filter1d

SLOW_DT = 0.01                       # s between points of a slow process


def slow(rng: np.random.Generator, duration: float, smooth_s: float, dt: float = SLOW_DT) -> tuple[np.ndarray, np.ndarray]:
    """(times, values) of a smooth random process over [0, duration] with std 1 (Gaussian-smoothed noise;
    `smooth_s` = how slowly it changes)."""
    n = int(np.ceil(duration / dt)) + 2
    g = gaussian_filter1d(rng.standard_normal(n), max(smooth_s / dt, 0.5), mode="wrap")
    g = g - g.mean()
    return np.arange(n) * dt, g / (g.std() or 1.0)


def walk(rng: np.random.Generator, duration: float, smooth_s: float, dt: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """(times, values) of a smoothed random walk going from its lowest 0 to its highest 1."""
    n = int(np.ceil(duration / dt)) + 2
    g = gaussian_filter1d(np.cumsum(rng.standard_normal(n)), max(smooth_s / dt, 0.5), mode="nearest")
    span = g.max() - g.min()
    return np.arange(n) * dt, (g - g.min()) / span if span > 0 else np.zeros(n)


def colored(rng: np.random.Generator, m: int, slope: float, fs: float, knee_hz: float = 0.5) -> np.ndarray:
    """m samples of noise with power ∝ 1 / (f² + knee²)^(slope/2) (slope 0 = white, 1 = pink, 2 = brown),
    std 1. The knee keeps the very slowest part from drifting without bound."""
    if m <= 2 or slope <= 0:
        return rng.standard_normal(m)
    n = next_fast_len(m, real=True)               # a length the FFT is fast for; cut back to m
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1.0 / fs)
    spec = spec / (f ** 2 + knee_hz ** 2) ** (slope / 4)
    spec[0] = 0.0
    x = np.fft.irfft(spec, n)[:m]
    return x / (x.std() or 1.0)


def spatial_field(rng: np.random.Generator, pos: np.ndarray, length_um: float, waves: int = 12) -> np.ndarray:
    """A smooth random value per channel (mean 0, std ~1) that changes over about `length_um` µm
    (sum of random plane waves); NaN positions get 0."""
    k = rng.standard_normal((waves, 2)) / max(length_um, 1e-6)
    phase = rng.uniform(0, 2 * np.pi, waves)
    p = np.nan_to_num(pos)
    v = np.sqrt(2.0 / waves) * np.cos(p @ k.T + phase[None, :]).sum(axis=1)
    return np.where(np.isnan(pos[:, 0]), 0.0, v)


def factors(rngs, pct: float) -> np.ndarray:
    """One factor per random generator, uniform in 1 ± pct %."""
    return np.array([1.0 + pct / 100.0 * r.uniform(-1.0, 1.0) for r in rngs]) if pct > 0 else np.ones(len(rngs))
