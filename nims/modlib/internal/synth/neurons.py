"""Neurons around the probe, as an extracellular recording sees them.

Each neuron has a place (x, y beside the probe, z = distance in front of it), a type and a firing pattern:
  * Waveform: a trough, a repolarisation peak and a small positive phase before it. Broad (pyramidal)
    cells: trough-to-peak 0.55–0.9 ms, small peak; narrow (interneurons): 0.25–0.4 ms, larger peak and
    higher rates. Every neuron's shape is drawn a little differently.
  * Footprint: the amplitude on a channel falls with the 3-D distance r as 1 / (1 + (r / half)²), so a
    neuron shows on the channels near it; farther channels also see the spike a little later, wider and
    with a relatively larger positive peak.
  * Firing: rates spread log-normally around the median; spikes form a renewal process with a dead time
    (refractory period). The rate drifts slowly with a fluctuation partly shared by all neurons (network
    state). Bursting cells fire bursts of 2–4 spikes 3–7 ms apart whose amplitude drops (×0.8 per spike)
    and width grows. Responding neurons fire after stimulus events (5–25 ms latency, ±1.5 ms jitter).
  * Every spike's amplitude varies a little; probe drift moves all neurons slowly along the probe (y), so
    their footprints shift over the recording.
With an LFP background (network.py, rhythm()): the state sets the rate, theta locks the firing to a
preferred phase (weaker in cortex), down states of sleep silence it (partly in CA1), and in each
sharp-wave ripple a share of the cells bursts (CA1 only).
"Distant" neurons sit 60–260 µm behind the near ones: individually below the noise, together they make the
background "hash" of a real recording.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nims.modlib.internal.synth import processes
from nims.modlib.internal.synth.geometry import extent

PRE_MS, POST_MS = 1.0, 2.8           # template window around the trough
FAR = 100_000                        # key offset of the distant neurons' random numbers
DRIFT_STEP_UM = 2.0
REACH_UV = 0.5                       # a neuron is left off channels where its trough is smaller
BURST_P = 0.2                        # a bursting cell's spike starts a burst with this probability


@dataclass
class Neuron:
    index: int                       # 1-based (distant neurons: FAR + j)
    x: float
    y: float
    z: float
    narrow: bool
    amp: float                       # µV trough right at the cell
    rate: float                      # Hz (median of the slow fluctuation)
    bursty: bool
    responds: bool
    latency: float                   # s after a stimulus event
    shape: tuple                     # (fall, rise, trough-to-peak, peak width, peak ratio, pre ratio); ms / ratio


def population(rng_of, pos: np.ndarray, near: int, far: int, amp_uv: float, rate_hz: float, narrow_frac: float,
               burst_frac: float, respond_frac: float, max_dist: float, y_of=None) -> list[Neuron]:
    """`near` neurons 10 … `max_dist` µm in front of the probe and `far` ones 60–260 µm behind them; `rng_of(i)` gives
    neuron i its own random numbers (adding neurons leaves the others as they were). y_of(rng, narrow, y):
    where along the probe a neuron sits in a brain region (network.placer; None = anywhere)."""
    x0, x1, y0, y1 = extent(pos)
    out = []
    for i in list(range(1, near + 1)) + [FAR + j for j in range(1, far + 1)]:
        r = rng_of(i)
        is_far = i > FAR
        margin = 150.0 if is_far else 40.0
        narrow = r.random() < narrow_frac
        x, y = r.uniform(x0 - margin, x1 + margin), r.uniform(y0 - margin, y1 + margin)
        if y_of is not None:
            y = float(y_of(r, narrow, y))
        z = r.uniform(max_dist + 60.0, max_dist + 260.0) if is_far else r.uniform(10.0, max(max_dist, 10.0))
        amp = amp_uv * np.exp(0.35 * r.standard_normal())
        rate = float(np.clip(rate_hz * np.exp(0.8 * r.standard_normal()) * (2.5 if narrow else 1.0), 0.02, 150.0))
        bursty = (not narrow) and r.random() < burst_frac
        responds = r.random() < respond_frac
        latency = r.uniform(0.005, 0.025)
        s = r.uniform(0.85, 1.15)
        if narrow:
            shape = (0.07 * s, 0.12 * s, r.uniform(0.25, 0.40), 0.13 * s, r.uniform(0.35, 0.6), r.uniform(0.0, 0.08))
        else:
            shape = (0.09 * s, 0.17 * s, r.uniform(0.55, 0.9), 0.30 * s, r.uniform(0.15, 0.35), r.uniform(0.03, 0.15))
        out.append(Neuron(i, x, y, z, narrow, float(amp), rate, bursty, responds, latency, shape))
    return out


def _wave(t_ms: np.ndarray, shape: tuple, width: float, peak_gain: float) -> np.ndarray:
    fall, rise, t2p, pw, pr, pre = shape
    fall, rise, t2p, pw = fall * width, rise * width, t2p * width, pw * width
    trough = -np.exp(-0.5 * (t_ms / np.where(t_ms < 0, fall, rise)) ** 2)
    peak = pr * peak_gain * np.exp(-0.5 * ((t_ms - t2p) / pw) ** 2)
    early = pre * np.exp(-0.5 * ((t_ms + 2.5 * fall) / (1.2 * fall)) ** 2)
    return trough + peak + early


def window(fs: float) -> tuple[int, int]:
    """(samples before the trough, template length)."""
    pre = int(np.ceil(PRE_MS * 1e-3 * fs))
    return pre, pre + int(np.ceil(POST_MS * 1e-3 * fs)) + 1


def footprint(nrn: Neuron, pos: np.ndarray, dy: float, half_um: float) -> np.ndarray:
    """3-D distance from the neuron (moved by dy along y) to each channel (inf = no position)."""
    d = np.hypot(np.hypot(pos[:, 0] - nrn.x, pos[:, 1] - (nrn.y - dy)), nrn.z)
    return np.where(np.isnan(d), np.inf, d)


def scale(r: np.ndarray, half_um: float) -> np.ndarray:
    return 1.0 / (1.0 + (r / half_um) ** 2)


def templates(nrn: Neuron, fs: float, pos_all: np.ndarray, rows: np.ndarray, dy: float, level: int,
              half_um: float) -> np.ndarray:
    """(len(rows), template length) µV waveforms on these channels (rows of pos_all) with the probe moved by
    dy µm and the spike at position `level` of a burst (0 = a single / first spike)."""
    pre, k = window(fs)
    t_ms = (np.arange(k) - pre) / fs * 1e3
    norm = -float(_wave(np.linspace(-PRE_MS, POST_MS, 2001), nrn.shape, 1.0, 1.0).min()) or 1.0
    r_near = float(footprint(nrn, pos_all, 0.0, half_um).min())
    r = footprint(nrn, pos_all[rows], dy, half_um)
    out = np.zeros((len(rows), k))
    for i, ri in enumerate(r):
        if not np.isfinite(ri):
            continue
        d = max(0.0, ri - r_near)
        width = min(1.6, 1.0 + 0.002 * d) * (1.0 + 0.06 * level)
        delay = min(0.3, 0.0012 * d)
        gain = min(1.6, 1.0 + 0.003 * d)
        out[i] = nrn.amp * scale(ri, half_um) * _wave(t_ms - delay, nrn.shape, width, gain) / norm
    return out


def reach(nrn: Neuron, pos_all: np.ndarray, rows: np.ndarray, drift_um: float, half_um: float) -> np.ndarray:
    """Which of these rows the neuron's spikes reach (trough ≥ REACH_UV somewhere along the drift)."""
    pos = pos_all[rows]
    dy = np.clip(nrn.y - pos[:, 1], 0.0, max(drift_um, 0.0))      # the drift step closest to each channel
    d = np.hypot(np.hypot(pos[:, 0] - nrn.x, pos[:, 1] - (nrn.y - dy)), nrn.z)
    d = np.where(np.isnan(d), np.inf, d)
    return nrn.amp * scale(d, half_um) >= REACH_UV


def train(rng: np.random.Generator, nrn: Neuron, t0: float, t1: float, refractory: float,
          op_t: np.ndarray | None, op_m: np.ndarray | None, stim: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(spike times, position in a burst) between t0 and t1. op_t / op_m: cumulative 'operational time'
    of the slow rate fluctuation (None = steady)."""
    span = t1 - t0
    if span <= 0 or nrn.rate <= 0:
        return np.zeros(0), np.zeros(0, int)
    mean = 1.0 / nrn.rate
    dead = min(refractory, 0.5 * mean)
    total = span if op_m is None else float(np.interp(t1, op_t, op_m) - np.interp(t0, op_t, op_m))
    chunks, last = [], rng.uniform(0, mean) - mean
    while last < total:
        isi = dead + rng.exponential(mean - dead, int(total * nrn.rate * 1.2) + 16)
        s = last + np.cumsum(isi)
        chunks.append(s)
        last = s[-1]
    s = np.concatenate(chunks)
    s = s[(s >= 0) & (s < total)]
    if op_m is None:
        t = t0 + s
    else:                                        # operational time → clock time
        m0 = np.interp(t0, op_t, op_m)
        t = np.interp(m0 + s, op_m, op_t)
    level = np.zeros(len(t), int)
    if nrn.bursty and len(t):
        starts = t[rng.random(len(t)) < BURST_P]
        extra_t, extra_l = [], []
        for b in starts:
            at = b
            for k in range(1, int(rng.integers(1, 4)) + 1):
                at = at + rng.uniform(0.003, 0.004) + 0.001 * k
                extra_t.append(at)
                extra_l.append(k)
        t = np.concatenate([t, extra_t])
        level = np.concatenate([level, np.array(extra_l, int)])
    if nrn.responds and len(stim):
        hit = stim[rng.random(len(stim)) < 0.7]
        first = hit + nrn.latency + rng.normal(0, 0.0015, len(hit))
        second = first[rng.random(len(first)) < 0.3]
        second = second + rng.uniform(0.004, 0.008, len(second))
        t = np.concatenate([t, first, second])
        level = np.concatenate([level, np.zeros(len(first), int), np.ones(len(second), int)])
    order = np.argsort(t, kind="stable")
    t, level = t[order], level[order]
    keep = (t >= t0) & (t < t1) & (np.diff(t, prepend=-np.inf) >= min(refractory, 0.0029))
    return t[keep], level[keep]


def fluctuation(shared: tuple[np.ndarray, np.ndarray], rng_own: np.random.Generator, duration: float,
                pct: float) -> tuple[np.ndarray, np.ndarray]:
    """(times, rate factor) of a neuron's slow rate change: 70 % the `shared` slow process (processes.slow,
    the same for all neurons), 30 % its own; pct = how much the rate swings."""
    t, g_shared = shared
    _, g_own = processes.slow(rng_own, duration, 1.5)
    sigma = pct / 100.0
    return t, np.exp(sigma * (np.sqrt(0.7) * g_shared + np.sqrt(0.3) * g_own[:len(t)]) - sigma ** 2 / 2)


def operational(t: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(times, cumulative operational time) of a rate factor m(t) (for train)."""
    return t, np.concatenate([[0.0], np.cumsum((m[1:] + m[:-1]) / 2 * np.diff(t))])


# with the brain's rhythms (network.py) -------------------------------------------------------------
STATE_RATE = (1.0, 0.8, 0.9)                 # active / rest / sleep
THETA_LOCK = {False: (0.5, np.pi), True: (0.7, np.pi - 0.6)}      # (depth, preferred phase) broad / narrow
RIPPLE_BOOST = {False: 25.0, True: 10.0}     # CA1: pyramidal cells ~8×, interneurons ~9× during ripples
RIPPLE_JOIN = {False: 0.4, True: 0.9}       # chance to take part in a ripple


def rhythm(nrn: Neuron, net, rng: np.random.Generator, coupling: tuple = (1.0, 1.0, 1.0)) -> np.ndarray:
    """Rate factor of a neuron on the network grid: the state's rate, theta phase locking (active), silence
    in down states (sleep) and bursts in the sharp-wave ripples it takes part in. coupling: (theta,
    ripple, down-state) strength where the neuron sits (network.coupling)."""
    theta_k, ripple_k, down_k = coupling
    m = STATE_RATE @ net.state
    depth, pref = THETA_LOCK[nrn.narrow]
    pref = pref + rng.normal(0, 0.5)
    m = m * (1 + theta_k * depth * np.clip(net.theta_env, 0, 1.5) / 1.5 * np.cos(net.theta_phase - pref))
    m = m * (1 - down_k * (1 - net.firing))
    if len(net.ripples) and ripple_k > 0:
        join = rng.random(len(net.ripples)) < RIPPLE_JOIN[nrn.narrow]
        boost = np.zeros(len(net.t))
        for tc, length, _ in net.ripples[join]:
            i0, i1 = np.searchsorted(net.t, [tc - length, tc + length])
            tt = net.t[i0:i1]
            boost[i0:i1] = np.maximum(boost[i0:i1], np.exp(-0.5 * ((tt - tc) / (length / 3)) ** 2))
        m = m * (1 + ripple_k * RIPPLE_BOOST[nrn.narrow] * boost)
    return np.clip(m, 0.0, None)
