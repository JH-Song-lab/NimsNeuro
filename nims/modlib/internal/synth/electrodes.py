"""The electrodes themselves: every contact has its own impedance, and the impedance decides

  * thermal (Johnson) noise: RMS = √(4 k T R B), with T = 310 K and B = half the sampling rate
    (≈ 8.8 µV at 300 kΩ and 30 kHz), plus the amplifier's own input noise;
  * how much of the signal reaches the amplifier: gain = Z_in / (Z_in + Z), Z_in = 13 MΩ (a high-impedance
    contact records everything a little smaller);
  * how much mains hum it picks up: proportional to its impedance (the same phase on all channels).
"Broken" contacts have 30 × the impedance: noisy, attenuated and humming, like a real bad channel.
"""
from __future__ import annotations

import numpy as np

K_BOLTZMANN = 1.380649e-23
TEMPERATURE_K = 310.0
INPUT_IMPEDANCE_KOHM = 13_000.0
BROKEN_FACTOR = 30.0
HUM_HARMONICS = 3


def impedances(rng_of, rng_pick: np.random.Generator, channels: list[int], median_kohm: float, spread_pct: float,
               broken: int) -> tuple[np.ndarray, list[int]]:
    """(impedance in kΩ of each of `channels`, the broken ones). rng_of(c): channel c's random numbers."""
    sigma = np.log1p(max(spread_pct, 0.0) / 100.0)
    z = np.array([median_kohm * np.exp(sigma * rng_of(c).standard_normal()) for c in channels])
    n_broken = min(max(int(broken), 0), len(channels))
    bad = sorted(int(c) for c in rng_pick.choice(channels, n_broken, replace=False)) if n_broken else []
    for c in bad:
        z[channels.index(c)] *= BROKEN_FACTOR
    return z, bad


def thermal_uv(z_kohm: np.ndarray, fs: float) -> np.ndarray:
    """Johnson noise RMS (µV) over 0 … fs / 2."""
    return np.sqrt(4 * K_BOLTZMANN * TEMPERATURE_K * np.asarray(z_kohm) * 1e3 * fs / 2) * 1e6


def gain(z_kohm: np.ndarray) -> np.ndarray:
    return INPUT_IMPEDANCE_KOHM / (INPUT_IMPEDANCE_KOHM + np.asarray(z_kohm))


def hum(t: np.ndarray, line_hz: float, phases: np.ndarray, fs: float) -> np.ndarray:
    """Unit mains hum (base + weaker harmonics below Nyquist) at times t."""
    y = np.zeros(len(t))
    for h in range(1, HUM_HARMONICS + 1):
        if line_hz * h < fs / 2:
            y += np.sin(2 * np.pi * line_hz * h * t + phases[h - 1]) / h
    return y
