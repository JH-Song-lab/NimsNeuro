"""Brain states and the rhythms every brain signal shares, plus where things sit along the probe.

One LFP background signal defines the "brain" of a recording (the first one switched on). From its
settings this module draws, the same for every signal that asks:
  * States over time: bouts of active waking (theta, movement), quiet rest (sharp-wave ripples) and
    slow-wave sleep (slow oscillation of up / down states, spindles), each bout ~`bout_s` long, blended
    over ~1 s at the changes.
  * Theta phase and size (active state), down states (sleep: nearly every neuron silent for 0.15–0.4 s),
    sharp-wave ripple events (rest, and up states of sleep), spindles (sleep) and movement (active).
Neurons that follow the LFP fire with these (theta phase, silent in down states, bursts in ripples);
body artifacts follow the movement.

Regions (anatomy): where the cell layer and cortical layers are, as a factor per channel for each
rhythm, and where neurons are placed:
  * Generic: every rhythm the same on all channels (theta shifts linearly along the probe).
  * Hippocampus (CA1): pyramidal layer at `layer_pct` % from the probe's top; theta grows and turns by
    up to 180° below it (towards the fissure); the sharp wave is negative below the layer (radiatum),
    slightly positive above; ripples only within ~±50 µm of the layer; pyramidal cells sit in the layer.
  * Cortex: the probe's top is `top_depth_um` below the surface; slow waves reverse sign at ~300 µm
    depth (positive in deep layers during down states); no neurons in layer 1 (< 100 µm).
  * Cortex over hippocampus: cortex above `boundary_pct` %, white matter ±50 µm around it (no cells),
    then CA1 with its pyramidal layer 200 µm below the white matter.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

from nims.modlib.internal.synth import processes
from nims.modlib.internal.synth.geometry import extent

DT = 0.002                                  # s between points of the shared grid
ACTIVE, REST, SLEEP = 0, 1, 2
GENERIC, HPC, CTX, CTX_HPC = "Generic", "Hippocampus (CA1)", "Cortex", "Cortex over hippocampus"
REGIONS = [GENERIC, HPC, CTX, CTX_HPC]
WHITE_MATTER_UM = 50.0
CA1_BELOW_UM = 200.0


@dataclass
class Network:
    t: np.ndarray                           # grid times
    state: np.ndarray                       # (3, n) weights of active / rest / sleep (sum 1)
    theta_phase: np.ndarray                 # radians
    theta_env: np.ndarray                   # theta size (0 outside the active state, ~1 inside)
    down: np.ndarray                        # 0 … 1 down state (already weighted by sleep)
    firing: np.ndarray                      # rate factor of up / down states (1 when awake)
    ripples: np.ndarray                     # (n, 3) centre time, length, frequency
    spindles: np.ndarray                    # (n, 3) start time, length, frequency
    move: np.ndarray                        # 0 … 1 movement

    def at(self, values: np.ndarray, t: np.ndarray) -> np.ndarray:
        return np.interp(t, self.t, values)


def _windows(t: np.ndarray, starts: np.ndarray, lengths: np.ndarray, edge: float) -> np.ndarray:
    """0 … 1 envelope that is 1 in [start, start + length) with raised-cosine edges of `edge` s."""
    env = np.zeros(len(t))
    for a, length in zip(starts, lengths):
        i0, i1 = np.searchsorted(t, [a - edge, a + length + edge])
        tt = t[i0:i1]
        rise = np.clip((tt - (a - edge)) / edge, 0, 1)
        fall = np.clip((a + length + edge - tt) / edge, 0, 1)
        w = 0.5 - 0.5 * np.cos(np.pi * np.minimum(rise, fall))
        env[i0:i1] = np.maximum(env[i0:i1], w)
    return env


def _states(w, rng, duration: float, t: np.ndarray) -> np.ndarray:
    p = np.array([w.active_pct, w.rest_pct, w.sleep_pct], float)
    p = p / p.sum() if p.sum() > 0 else np.array([1.0, 0.0, 0.0])
    ind = np.zeros((3, len(t)))
    if np.count_nonzero(p) == 1:
        ind[int(np.argmax(p))] = 1.0
        return ind
    # the natural order: active → rest → sleep → rest → active …, skipping states with no share; bout
    # lengths make each state's share of the time match (rest comes twice per cycle when sleep is on)
    cycle = [s for s in (ACTIVE, REST, SLEEP, REST) if p[s] > 0]
    if cycle and cycle[-1] == cycle[0]:
        cycle = cycle[:-1]
    visits = np.array([cycle.count(s) for s in range(3)], float)
    mean = np.where(visits > 0, w.bout_s * p * len(cycle) / np.maximum(visits, 1), 0.0)
    r = rng(30)
    at, pos = 0.0, int(r.integers(len(cycle)))
    while at < duration:
        cur = cycle[pos % len(cycle)]
        length = max(3.0, float(r.gamma(4.0, max(mean[cur], 1.0) / 4.0)))
        i0, i1 = np.searchsorted(t, [at, at + length])
        ind[cur, i0:i1] = 1.0
        at += length
        pos += 1
    ind = gaussian_filter1d(ind, 0.5 / DT, axis=1, mode="nearest")
    return ind / np.maximum(ind.sum(axis=0, keepdims=True), 1e-12)


def _thinned(r: np.random.Generator, t: np.ndarray, rate: np.ndarray, gap: float) -> np.ndarray:
    """Event times of a Poisson process with this rate over the grid (at least `gap` s apart)."""
    top = float(rate.max()) if len(rate) else 0.0
    if top <= 0:
        return np.zeros(0)
    cand = np.sort(r.uniform(t[0], t[-1], r.poisson(top * (t[-1] - t[0]))))
    keep = r.random(len(cand)) < np.interp(cand, t, rate) / top
    cand = cand[keep]
    return cand[np.diff(cand, prepend=-np.inf) >= gap]


def build(w, rng, duration: float) -> Network:
    """The shared brain of an LFP background signal `w` (rng(*key): its random numbers)."""
    t = np.arange(int(np.ceil(duration / DT)) + 2) * DT
    state = _states(w, rng, duration, t)
    ts, g = processes.slow(rng(3), duration, 1.0)
    cyc_f = w.theta_hz + 0.6 * np.interp(t, ts, g)
    theta_phase = 2 * np.pi * np.concatenate([[0.0], np.cumsum((cyc_f[1:] + cyc_f[:-1]) / 2 * DT)])
    ts, g = processes.slow(rng(4), duration, 0.8)
    theta_env = np.interp(t, ts, np.exp(0.4 * g - 0.08)) * state[ACTIVE]

    sleep = state[SLEEP]
    down_raw = np.zeros(len(t))
    if w.slow_uv > 0 and sleep.max() > 0.5 and w.slow_hz > 0:
        r = rng(31)
        starts, lengths, at = [], [], 0.0
        while at < duration:
            at += float(np.exp(0.3 * r.standard_normal())) / w.slow_hz
            length = float(r.uniform(0.15, 0.4))
            if np.interp(at, t, sleep) > 0.5:
                starts.append(at)
                lengths.append(length)
        down_raw = _windows(t, np.array(starts), np.array(lengths), 0.04)
    down = down_raw * sleep
    firing = (1 - sleep) + sleep * (1.2 - 1.17 * down_raw)

    r = rng(33)
    rip_rate = w.ripple_rate_hz * (state[REST] + 1.3 * sleep * (1 - down_raw))
    has_hpc = w.region != CTX
    rip_t = _thinned(r, t, rip_rate, 0.12) if has_hpc and (w.sharp_uv > 0 or w.ripple_uv > 0) else np.zeros(0)
    ripples = np.column_stack([rip_t, r.uniform(0.04, 0.1, len(rip_t)), r.uniform(150, 220, len(rip_t))])
    r = rng(34)
    sp_t = _thinned(r, t, w.spindle_rate_hz * sleep, 2.0) if w.spindle_uv > 0 else np.zeros(0)
    spindles = np.column_stack([sp_t, r.uniform(0.5, 1.5, len(sp_t)), r.uniform(11, 15, len(sp_t))])

    ts, g = processes.slow(rng(35), duration, 1.0)
    move = state[ACTIVE] * np.clip((np.interp(t, ts, g) + 0.2) / 1.0, 0, 1)
    return Network(t, state, theta_phase, theta_env, down, firing, ripples, spindles, move)


# anatomy -----------------------------------------------------------------------------------------
def _levels(w, pos) -> dict:
    """Heights (µm, y) of the anatomical landmarks along the probe."""
    x0, x1, y0, y1 = extent(pos)
    span = (y1 - y0) or 1.0
    out = {"top": y1, "bottom": y0}
    if w.region == HPC:
        out["layer"] = y1 - w.layer_pct / 100.0 * span
    elif w.region == CTX:
        out["surface"] = y1 + w.top_depth_um
    elif w.region == CTX_HPC:
        out["boundary"] = y1 - w.boundary_pct / 100.0 * span
        out["surface"] = y1 + w.top_depth_um
        out["layer"] = out["boundary"] - WHITE_MATTER_UM - CA1_BELOW_UM
    return out


def _hpc(d: np.ndarray) -> dict:
    """CA1 factors at d µm below the pyramidal layer (negative = above)."""
    sw = np.where(d > 0, -(d / 150.0) * np.exp(1 - d / 150.0) + 0.3 * np.exp(-d / 40.0), 0.3 * np.exp(d / 150.0))
    return {"theta": np.clip(0.5 + 0.5 * np.clip(d / 250.0, -0.6, 1.2), 0.2, None),
            "theta_lag": np.pi * np.clip(d / 300.0, 0, 1), "gamma": 0.6 + 0.4 * np.exp(-0.5 * ((d - 100) / 150) ** 2),
            "sharp": sw, "ripple": np.exp(-0.5 * (d / 50.0) ** 2), "slow": np.full(len(d), 0.4),
            "spindle": np.full(len(d), 0.3)}


def _ctx(depth: np.ndarray) -> dict:
    n = len(depth)
    return {"theta": np.full(n, 0.25), "theta_lag": np.zeros(n), "gamma": np.ones(n), "sharp": np.zeros(n),
            "ripple": np.zeros(n), "slow": np.tanh((depth - 300.0) / 150.0), "spindle": np.ones(n)}


def profiles(w, pos: np.ndarray) -> dict:
    """{rhythm: factor per channel} (theta_lag in radians) for the region of LFP settings `w`."""
    y = np.nan_to_num(pos[:, 1])
    lv = _levels(w, pos)
    n = len(y)
    if w.region == HPC:
        return _hpc(lv["layer"] - y)
    if w.region == CTX:
        return _ctx(lv["surface"] - y)
    if w.region == CTX_HPC:
        c, h = _ctx(lv["surface"] - y), _hpc(lv["layer"] - y)
        k = np.clip((lv["boundary"] - y) / WHITE_MATTER_UM * 0.5 + 0.5, 0, 1)    # 0 cortex … 1 hippocampus
        return {key: (1 - k) * c[key] + k * h[key] for key in c}
    lag = np.deg2rad(w.theta_shift_deg * (lv["top"] - y) / 100.0)
    one = np.ones(n)
    return {"theta": one, "theta_lag": lag, "gamma": one, "sharp": one, "ripple": one, "slow": one, "spindle": one}


def coupling(w, pos: np.ndarray, y: float) -> tuple[float, float, float]:
    """(theta locking, ripple participation, down-state silencing) factors of a neuron at height y:
    cortex cells are weakly theta-locked, ignore ripples and fall silent in down states; CA1 cells are
    strongly theta-locked, burst in ripples and are only partly silenced by the cortical down states."""
    if w.region == GENERIC:
        return 1.0, 1.0, 1.0
    lv = _levels(w, pos)
    in_ctx = w.region == CTX or (w.region == CTX_HPC and y > lv["boundary"])
    return (0.3, 0.0, 1.0) if in_ctx else (1.0, 1.0, 0.5)


def placer(w, pos: np.ndarray):
    """y_of(rng, narrow, y) → where a neuron sits along the probe in this region (y = a uniform draw),
    or None for the generic region."""
    if w.region == GENERIC:
        return None
    lv = _levels(w, pos)

    def hpc(r, narrow):
        return lv["layer"] + r.normal(0, 80.0 if narrow else 20.0)

    def ctx(r, y, lo):
        for _ in range(20):                  # not in layer 1 (or below the cortex)
            if lv["surface"] - y >= 100.0 and y >= lo:
                return y
            y = r.uniform(lo, max(lo + 1.0, lv["surface"] - 100.0))
        return y

    def y_of(r, narrow, y):
        if w.region == HPC:
            return hpc(r, narrow)
        if w.region == CTX:
            return ctx(r, y, lv["bottom"] - 40.0)
        if r.random() < 0.4:
            return hpc(r, narrow)
        return ctx(r, y, lv["boundary"] + WHITE_MATTER_UM)
    return y_of
