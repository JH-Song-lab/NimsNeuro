"""Artifacts from the body: what a real recording picks up besides the neurons.

  * Heartbeat (ECG pick-up): a QRS complex (~10 ms) and a T wave (a quarter period later), every beat;
    the heart rate varies a few percent (slowly and beat to beat).
  * Breathing: a slow asymmetric wave at the breathing rate (varies ±8 %).
  * Muscle (EMG): 20–500 Hz noise during movement (from neck / jaw / leg muscles).
  * Motion artifacts: a jump and slow return (50–300 ms, with a small bounce) at the start of a
    movement, its size different on every channel (cable / connector movement).
  * Hum during movement: extra mains hum while the animal moves (cables swinging near mains wiring).
Movement comes from the recording's other signals when it has them (Nerve / muscle units, or the LFP
background's active state), otherwise from random movements a few times a minute.
"""
from __future__ import annotations

import numpy as np
from scipy.fft import next_fast_len
from scipy.ndimage import gaussian_filter1d

from nims.modlib.internal.synth import processes
from nims.modlib.internal.synth.electrodes import hum


def beats(rng: np.random.Generator, bpm: float, duration: float) -> np.ndarray:
    """Times of the heartbeats."""
    if bpm <= 0:
        return np.zeros(0)
    ts, g = processes.slow(rng, duration, 3.0)
    period = 60.0 / bpm
    out, at = [], float(rng.uniform(0, period))
    while at < duration:
        out.append(at)
        at += period * (1 + 0.03 * np.interp(at, ts, g) + 0.01 * rng.standard_normal())
    return np.array(out)


def ecg(fs: float, bpm: float) -> tuple[int, np.ndarray]:
    """(samples before the R peak, unit ECG waveform: R peak = 1)."""
    period = 60.0 / max(bpm, 1.0)
    t_wave = 0.25 * period
    t = np.arange(-0.02, t_wave + 0.08 * period + 0.02, 1.0 / fs)
    g = lambda c, s: np.exp(-0.5 * ((t - c) / s) ** 2)              # noqa: E731
    wave = -0.25 * g(-0.006, 0.002) + g(0.0, 0.0025) - 0.35 * g(0.006, 0.003) + 0.25 * g(t_wave, 0.06 * period)
    return int(np.sum(t < 0)), wave


def breathing_phase(rng: np.random.Generator, per_min: float, duration: float) -> tuple[np.ndarray, np.ndarray]:
    """(slow grid times, breathing phase in radians): the rate varies ±8 % over seconds."""
    ts, g = processes.slow(rng, duration, 5.0)
    f = per_min / 60.0 * (1 + 0.08 * g)
    return ts, 2 * np.pi * np.concatenate([[0.0], np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(ts))])


def breathing(t: np.ndarray, ts: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """Unit breathing wave at times t."""
    p = np.interp(t, ts, phase)
    return np.sin(p) + 0.3 * np.sin(2 * p)


def emg(rng: np.random.Generator, m: int, fs: float) -> np.ndarray:
    """m samples of 20–500 Hz noise, std 1."""
    if m <= 2:
        return np.zeros(m)
    n = next_fast_len(m, real=True)
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1.0 / fs)
    spec *= 1.0 / (1 + (20.0 / np.maximum(f, 1e-9)) ** 4) / (1 + (f / 500.0) ** 4)
    x = np.fft.irfft(spec, n)[:m]
    return x / (x.std() or 1.0)


def own_movement(rng: np.random.Generator, per_min: float, duration: float, dt: float = 0.002):
    """(times, 0 … 1) random movements of 0.5–3 s, `per_min` a minute."""
    t = np.arange(int(np.ceil(duration / dt)) + 2) * dt
    env = np.zeros(len(t))
    for a in rng.uniform(0, duration, rng.poisson(per_min / 60.0 * duration)):
        i0, i1 = np.searchsorted(t, [a, a + rng.uniform(0.5, 3.0)])
        env[i0:i1] = 1.0
    return t, np.clip(gaussian_filter1d(env, 0.05 / dt, mode="nearest"), 0, 1)


def onsets(t: np.ndarray, move: np.ndarray) -> np.ndarray:
    """Times where a movement starts (rises through 0.5)."""
    up = np.flatnonzero((move[1:] >= 0.5) & (move[:-1] < 0.5))
    return t[up + 1]


def motion(rng: np.random.Generator, fs: float) -> np.ndarray:
    """One motion artifact (peak ~1), up to 1 s long."""
    t = np.arange(int(fs * 1.0)) / fs
    rise, decay = rng.uniform(0.005, 0.02), rng.uniform(0.05, 0.3)
    bounce = rng.uniform(0.0, 0.3) * np.sin(2 * np.pi * rng.uniform(5, 15) * t) * np.exp(-t / 0.15)
    y = (1 - np.exp(-t / rise)) * np.exp(-t / decay) + bounce
    return y / (np.abs(y).max() or 1.0)


def moving_hum(t: np.ndarray, line_hz: float, phases: np.ndarray, fs: float) -> np.ndarray:
    return hum(t, line_hz, phases, fs)
