"""Local field potential (LFP) background over the probe, following the brain's states (network.py).

  * Broadband: 1/f^slope noise from up to 64 sources in the tissue around the probe. Each channel mixes
    the sources by a Gaussian of their distance (width = the correlation length), plus 15 % of its own
    noise, so nearby channels look alike and far ones differ. Larger in rest (×1.3) and sleep (×1.7).
  * Theta (active state): frequency wanders ±0.6 Hz, size waxes and wanes; per channel size and phase
    lag from the region (CA1: grows and turns by 180° below the cell layer).
  * Gamma: bursts at a wandering frequency (±4 Hz), in the active state (weaker at rest), its size
    varying over ~100 µm; optionally strongest at the theta peak (phase-amplitude coupling).
  * Sharp-wave ripples (rest, sleep up states): a ~50 ms sharp wave (CA1: negative below the layer)
    with a 150–220 Hz ripple confined to the cell layer.
  * Slow oscillation (sleep): a deflection in each down state (cortex: positive in deep layers,
    reversed above ~300 µm). Spindles (sleep): 11–15 Hz, 0.5–1.5 s, waxing and waning.
It is computed at up to 4 kHz and interpolated to the sampling rate (an LFP has little power above).
"""
from __future__ import annotations

import numpy as np

from nims.modlib.internal.synth import network, processes
from nims.modlib.internal.synth.geometry import extent

LFP_FS = 4000.0
MAX_SOURCES = 64
PRIVATE = 0.15
STATE_BROADBAND = (1.0, 1.3, 1.7)


def _sources(pos: np.ndarray, length: float) -> np.ndarray:
    """Positions of the broadband sources: a grid around the probe, about length / 2 apart."""
    x0, x1, y0, y1 = extent(pos)
    x0, x1, y0, y1 = x0 - length, x1 + length, y0 - length, y1 + length
    step = max(length / 2, 1e-3)
    while True:
        nx, ny = int(np.floor((x1 - x0) / step)) + 1, int(np.floor((y1 - y0) / step)) + 1
        if nx * ny <= MAX_SOURCES:
            break
        step *= 1.25
    xs = np.linspace(x0, x1, nx) if nx > 1 else np.array([(x0 + x1) / 2])
    ys = np.linspace(y0, y1, ny) if ny > 1 else np.array([(y0 + y1) / 2])
    gx, gy = np.meshgrid(xs, ys)
    return np.column_stack([gx.ravel(), gy.ravel()])


def _phase(t_slow: np.ndarray, f_slow: np.ndarray, t: np.ndarray) -> np.ndarray:
    """2π ∫ f dt at times t (frequency given on the slow grid)."""
    cyc = np.concatenate([[0.0], np.cumsum((f_slow[1:] + f_slow[:-1]) / 2 * np.diff(t_slow))])
    return 2 * np.pi * np.interp(t, t_slow, cyc)


def _events(x, t_l, fs_l, rows_factor, events, half: float, wave):
    """Add rows_factor ⊗ wave(tt, event) around each event (± half s) into x."""
    m = len(t_l)
    for ev in events:
        i0 = max(0, int(np.floor((ev[0] - half) * fs_l)))
        i1 = min(m, int(np.ceil((ev[0] + half + (ev[1] if half == 0 else 0)) * fs_l)) + 1)
        if i1 <= i0:
            continue
        x[:, i0:i1] += (rows_factor[:, None] * wave(t_l[i0:i1], ev)[None, :]).astype(np.float32)


def render(w, rng, pos: np.ndarray, rows: list[int], factor: np.ndarray, fs: float, duration: float,
           hi: int, net: network.Network) -> tuple[np.ndarray, np.ndarray]:
    """(grid times, (len(rows), grid samples) µV) of the LFP on these channels (0-based rows of pos) up to
    sample `hi`, on a grid of up to LFP_FS Hz (see resample). `w`: the settings, `rng(*key)`: the signal's
    random numbers, `factor`: per-row amplitude factor, `net`: this signal's brain (network.build)."""
    fs_l = min(fs, LFP_FS)
    m = int(np.ceil(hi / fs * fs_l)) + 2                     # grid samples up to the last one needed
    t_l = np.arange(m) / fs_l
    sel = pos[rows]
    x = np.zeros((len(rows), m), np.float32)
    ok = (~np.isnan(sel[:, 0])).astype(float)
    prof = {k: v[rows] * ok for k, v in network.profiles(w, pos).items()}
    state = np.array([net.at(net.state[i], t_l) for i in range(3)])

    if w.rms_uv > 0:
        src = _sources(pos, w.corr_um)
        d = np.hypot(sel[:, None, 0] - src[None, :, 0], sel[:, None, 1] - src[None, :, 1])
        weight = np.nan_to_num(np.exp(-0.5 * (d / max(w.corr_um, 1e-3)) ** 2))
        norm = np.linalg.norm(weight, axis=1, keepdims=True)
        weight = np.divide(weight, norm, out=np.zeros_like(weight), where=norm > 0)
        used = np.flatnonzero(weight.max(axis=0) > 1e-6)
        bb = np.zeros((len(rows), m), np.float32)
        for k in used:
            src_k = processes.colored(rng(1, int(k)), m, w.slope, fs_l).astype(np.float32)
            bb += (w.rms_uv * np.sqrt(1 - PRIVATE) * weight[:, k:k + 1]).astype(np.float32) * src_k[None, :]
        for i, r in enumerate(rows):
            bb[i] += w.rms_uv * np.sqrt(PRIVATE) * processes.colored(rng(2, int(r)), m, w.slope, fs_l)
        x += bb * (STATE_BROADBAND @ state).astype(np.float32)[None, :]

    theta_phase = net.at(net.theta_phase, t_l)
    if w.theta_uv > 0:
        env = w.theta_uv * net.at(net.theta_env, t_l)
        size = np.clip(1.0 + 0.25 * processes.spatial_field(rng(5), pos, 400.0)[rows], 0.2, None) * prof["theta"]
        x += size[:, None] * env[None, :] * np.cos(theta_phase[None, :] - prof["theta_lag"][:, None])
    if w.gamma_uv > 0:
        ts, g = processes.slow(rng(6), duration, 1.0)
        phase = _phase(ts, w.gamma_hz + 4.0 * g, t_l)
        ts, g = processes.slow(rng(7), duration, 0.15)
        env = np.interp(t_l, ts, np.exp(0.8 * g - 0.64))          # bursts (log-normal), RMS 1
        if w.gamma_locked:                                         # strongest at the theta peak, RMS 1
            env = env * (1 + np.cos(theta_phase)) ** 2 / np.sqrt(4.375)
        env = env * (state[network.ACTIVE] + 0.4 * state[network.REST])
        local = np.clip(1.0 + 0.5 * processes.spatial_field(rng(8), pos, 100.0)[rows], 0.0, None) * prof["gamma"]
        lag = np.deg2rad(rng(9).uniform(-20, 20, len(pos)))[rows]
        x += local[:, None] * w.gamma_uv * env[None, :] * np.sin(phase[None, :] - lag[:, None])
    if len(net.ripples) and (w.sharp_uv > 0 or w.ripple_uv > 0):
        sharp = w.sharp_uv * prof["sharp"]
        ripple = w.ripple_uv * prof["ripple"]
        phase0 = rng(10).uniform(0, 2 * np.pi, len(net.ripples))
        events = np.column_stack([net.ripples, phase0])
        _events(x, t_l, fs_l, sharp, events, 0.12, lambda tt, ev: np.exp(-0.5 * ((tt - ev[0]) / 0.025) ** 2))
        _events(x, t_l, fs_l, ripple, events, 0.12, lambda tt, ev: np.exp(-0.5 * ((tt - ev[0]) / (ev[1] / 4)) ** 2)
                * np.sin(2 * np.pi * min(ev[2], 0.45 * fs_l) * (tt - ev[0]) + ev[3]))
    if w.slow_uv > 0 and net.down.max() > 0:
        x += (w.slow_uv * prof["slow"])[:, None].astype(np.float32) * net.at(net.down, t_l)[None, :].astype(np.float32)
    if len(net.spindles) and w.spindle_uv > 0:
        size = w.spindle_uv * prof["spindle"] * np.clip(1 + 0.3 * processes.spatial_field(rng(11), pos, 500.0)[rows],
                                                        0, None)
        phase0 = rng(12).uniform(0, 2 * np.pi, len(net.spindles))
        events = np.column_stack([net.spindles, phase0])
        _events(x, t_l, fs_l, size, events, 0.0, lambda tt, ev: np.sin(np.pi * np.clip((tt - ev[0]) / ev[1], 0, 1)) ** 2
                * np.sin(2 * np.pi * ev[2] * (tt - ev[0]) + ev[3]))

    x *= np.asarray(factor, np.float32)[:, None]
    return t_l, x


def resample(t_l: np.ndarray, row: np.ndarray, fs: float, lo: int, hi: int) -> np.ndarray:
    """Samples [lo, hi) at fs of one grid row."""
    if len(t_l) > 1 and abs(t_l[1] * fs - 1.0) < 1e-9:      # the grid is the sampling rate
        return row[lo:hi]
    return np.interp(np.arange(lo, hi) / fs, t_l, row)
