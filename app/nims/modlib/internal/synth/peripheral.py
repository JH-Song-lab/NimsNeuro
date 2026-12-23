"""Units of a peripheral recording (nerve / muscle electrodes), firing with movement.

  * Movement: bouts of `bout_s` (mean) separated by pauses of `pause_s`, rhythmic steps inside the
    bouts (`step_hz`, ~40 % of each step cycle active), or steady; 0 … 1, smoothed over ~0.1 s.
  * Recruitment: every unit has its own threshold; when the movement drive passes it the unit fires,
    faster the stronger the drive (size principle: small units first, large ones last).
  * Nerve fibres (axons): a four-phase waveform like a hook / cuff electrode on a mammalian nerve
    (P1 at −1.1 ms, trough, P2 at +1.5 ms, late negative wave at +3.3 ms, back at ~4.5 ms; trough
    FWHM ~0.9 ms), every fibre drawn a little differently; the same spike reaches channels farther
    along the nerve (y) later by the fibre's conduction velocity (log-normal around `velocity_m_s`).
    Firing: irregular (gamma ISI, shape 2), refractory 1 ms.
  * Muscle (motor units, EMG): multiphasic motor unit potentials 6–15 ms long, large and seen on all
    channels alike (muscle fields spread over millimetres); firing regular (ISI CV ~0.2) at 8–30 Hz.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

from nims.modlib.internal.synth.geometry import extent

DT = 0.002
NERVE, MUSCLE = "Nerve fibres (axons)", "Muscle (motor units, EMG)"
BOUTS, RHYTHMIC, STEADY = "Movement bouts", "Rhythmic steps in bouts", "Steady"
ACTIVITIES = [BOUTS, RHYTHMIC, STEADY]


def movement(rng: np.random.Generator, w, duration: float) -> tuple[np.ndarray, np.ndarray]:
    """(grid times, 0 … 1 movement)."""
    t = np.arange(int(np.ceil(duration / DT)) + 2) * DT
    if w.activity == STEADY:
        return t, np.ones(len(t))
    on = np.zeros(len(t))
    at = float(rng.exponential(max(w.pause_s, 0.1)))
    while at < duration:
        length = max(0.3, float(rng.exponential(max(w.bout_s, 0.1))))
        i0, i1 = np.searchsorted(t, [at, at + length])
        on[i0:i1] = 1.0
        at += length + max(0.3, float(rng.exponential(max(w.pause_s, 0.1))))
    if w.activity == RHYTHMIC and w.step_hz > 0:
        jitter = gaussian_filter1d(rng.standard_normal(len(t)), 0.5 / DT, mode="wrap")
        jitter = 0.05 * jitter / (jitter.std() or 1.0)
        phase = np.cumsum(w.step_hz * (1 + jitter)) * DT
        on = on * (np.mod(phase, 1.0) < 0.4)
    env = gaussian_filter1d(on, 0.05 / DT, mode="nearest")
    return t, np.clip(env * rng.uniform(0.8, 1.0), 0.0, 1.0)


@dataclass
class Unit:
    index: int
    x: float
    y: float                          # nerve: the end the spike starts from (direction); muscle: centre
    amp: float                        # µV at the nearest channel
    threshold: float                  # drive needed to fire
    peak_hz: float
    velocity: float                   # m/s (nerve)
    phases: tuple                     # ((time ms, size, width ms), …)


def units(rng_of, pos: np.ndarray, w) -> list[Unit]:
    x0, x1, y0, y1 = extent(pos)
    out = []
    order = np.argsort([rng_of(i).random() for i in range(1, w.units + 1)])     # recruitment order
    for rank, i in enumerate(order, start=1):
        r = rng_of(int(i) + 1000)
        frac = (rank - 0.5) / w.units
        threshold = 0.05 + 0.75 * frac
        size = 0.4 + 1.2 * frac                                     # later recruited = larger
        if w.source == NERVE:
            s = r.uniform(0.8, 1.25)
            phases = ((-1.1 * s, r.uniform(0.2, 0.4), 0.35 * s), (0.0, -1.0, 0.38 * s),
                      (1.5 * s, r.uniform(0.3, 0.6), 0.5 * s), (3.3 * s, -r.uniform(0.08, 0.2), 0.7 * s))
            peak = r.uniform(0.5, 1.5) * w.rate_hz
        else:
            n = int(r.integers(3, 6))
            at, sign, phases = 0.0, -1.0, []
            for _ in range(n):
                width = r.uniform(0.8, 1.6)
                phases.append((at, sign * r.uniform(0.4, 1.0) * (1.0 if not phases else 0.8), width))
                at += r.uniform(1.6, 3.0)
                sign = -sign
            phases = tuple((pt - phases[0][0], a, wd) for pt, a, wd in phases)
            peak = r.uniform(0.8, 1.2) * w.rate_hz
        start = (y1 if r.random() < 0.5 else y0) if w.source == NERVE else r.uniform(y0, y1)
        out.append(Unit(int(i), r.uniform(x0 - 200, x1 + 200), start, w.amplitude_uv * size *
                        float(np.exp(0.3 * r.standard_normal())), threshold, peak,
                        float(w.velocity_m_s * np.exp(0.4 * r.standard_normal())), phases))
    return out


def window(u: Unit, fs: float, delay_ms: float = 0.0) -> tuple[int, int, np.ndarray]:
    """(samples before 0, template length, times in ms) with room for conduction delays up to delay_ms."""
    first = min(pt - 3 * wd for pt, _, wd in u.phases)
    last = max(pt + 3 * wd for pt, _, wd in u.phases) + delay_ms
    pre = int(np.ceil(-first * 1e-3 * fs))
    k = pre + int(np.ceil(last * 1e-3 * fs)) + 1
    return pre, k, (np.arange(k) - pre) / fs * 1e3


def templates(u: Unit, w, fs: float, pos: np.ndarray, rows: np.ndarray) -> tuple[int, np.ndarray]:
    """(samples before 0, (len(rows), length) µV) of a unit on these channels."""
    ys = np.nan_to_num(pos[:, 1])
    delays = np.abs(ys - u.y) / (u.velocity * 1000.0) if w.source == NERVE else np.zeros(len(pos))   # ms
    pre, k, t_ms = window(u, fs, float(delays.max()) if len(delays) else 0.0)
    out = np.zeros((len(rows), k))
    for i, row in enumerate(rows):
        x, y = pos[row]
        if np.isnan(x):
            continue
        if w.source == NERVE:
            size = 1.0 / (1.0 + ((x - u.x) / 300.0) ** 2)
        else:
            size = 1.0 / (1.0 + (np.hypot(x - u.x, y - u.y) / 3000.0) ** 2)
        wave = sum(a * np.exp(-0.5 * ((t_ms - delays[row] - pt) / wd) ** 2) for pt, a, wd in u.phases)
        out[i] = u.amp * size * wave
    return pre, out


def train(rng: np.random.Generator, u: Unit, w, t: np.ndarray, move: np.ndarray, t0: float, t1: float) -> np.ndarray:
    """Spike times of a unit: rate = base + peak × (drive above its threshold), gamma ISIs."""
    drive = np.clip((move - u.threshold) / max(1 - u.threshold, 1e-6), 0, 1)
    if w.source == NERVE:
        rate, shape, dead = w.base_hz + u.peak_hz * drive, 2.0, 0.001
    else:
        rate, shape, dead = np.where(drive > 0, 8.0 + (u.peak_hz - 8.0) * drive, 0.0), 25.0, 0.02
    cum = np.concatenate([[0.0], np.cumsum((rate[1:] + rate[:-1]) / 2 * np.diff(t))])
    lo, hi = np.interp([t0, t1], t, cum)
    if hi - lo <= 0:
        return np.zeros(0)
    n = int((hi - lo) * 1.3) + 20
    s = lo + rng.uniform(0, 1) + np.cumsum(rng.gamma(shape, 1.0 / shape, n))
    while s[-1] < hi:
        s = np.concatenate([s, s[-1] + np.cumsum(rng.gamma(shape, 1.0 / shape, n))])
    s = s[s < hi]
    times = np.interp(s, cum, t)
    return times[np.diff(times, prepend=-np.inf) >= dead]
