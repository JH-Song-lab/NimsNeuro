"""Rendering of the Signal generator's realistic kinds into its output (the block calls these with its
render context `ctx` and output `out`; see signal_generator.py). Shared between signals:
  * the brain (network.build) of the first LFP background switched on: neurons fire with it, body
    artifacts move with its active state;
  * the movement of the first Nerve / muscle signal (or else the brain's): units, EMG and motion
    artifacts all come with the same movements.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from nims.framework.core.warnings import warn

from nims.modlib.internal.synth import body, chain, electrodes, lfp, network, neurons, peripheral, processes
from nims.modlib.internal.synth.settings import SAME_AS_FIRST

NEURONS, LFP_BG, ELECTRODES = "Neurons", "LFP background", "Electrodes"
PERIPHERAL, BODY, AMPLIFIER = "Nerve / muscle units", "Body artifacts", "Amplifier / ADC"
SPATIAL = (NEURONS, LFP_BG, PERIPHERAL)          # use the probe layout
LAST = (ELECTRODES, AMPLIFIER)                   # change what the other signals made: after them, in this order
CHUNK = 1 << 20


# shared state ------------------------------------------------------------------------------------
def network_of(ctx, s) -> network.Network:
    key = ("network", s.id)
    if key not in ctx.cache:
        ctx.cache[key] = network.build(s.settings, lambda *k: ctx.rng(s, *k), ctx.n / ctx.fs)
    return ctx.cache[key]


def brain(ctx):
    """(LFP signal, its network) of the recording's brain, or (None, None)."""
    s = next((s for s in ctx.signals if s.on and s.kind == LFP_BG), None)
    return (s, network_of(ctx, s)) if s is not None else (None, None)


def _own_movement(ctx, s):
    key = ("movement", s.id)
    if key not in ctx.cache:
        ctx.cache[key] = peripheral.movement(ctx.rng(s, 50), s.settings, ctx.n / ctx.fs)
    return ctx.cache[key]


def movement(ctx):
    """(times, 0 … 1) of the recording's movement, or None."""
    first = next((s for s in ctx.signals if s.on and s.kind == PERIPHERAL and s.settings.activity != SAME_AS_FIRST),
                 None)
    if first is not None:
        return _own_movement(ctx, first)
    _, net = brain(ctx)
    if net is not None and net.move.max() > 0:
        return net.t, net.move
    return None


def placed(s, ctx, chans) -> tuple[np.ndarray, list[int]]:
    """(probe positions, the chans that have one) for a signal that depends on space."""
    pos, missing = ctx.positions()
    left = [c for c in chans if c in missing]
    if left and not ctx.cache.get("warned positions"):
        ctx.cache["warned positions"] = True
        warn(f"{ctx.block}: the probe layout '{ctx.probe}' has no contact for channel(s) "
             f"{', '.join(map(str, left))}; {s.kind} leaves them out (choose another probe layout or fewer "
             "channels).")
    return pos, [c for c in chans if c not in missing]


# neurons -----------------------------------------------------------------------------------------
def render_neurons(k, s, ctx, out, chans):
    w = s.settings
    pos, chans = placed(s, ctx, chans)
    if not chans:
        return
    fs, dur = ctx.fs, ctx.n / ctx.fs
    a, b = ctx.span(w)
    t0, t1 = a / fs, b / fs
    lfp_s, net = brain(ctx) if w.follow_lfp else (None, None)
    y_of = network.placer(lfp_s.settings, pos) if lfp_s is not None else None
    pop = neurons.population(lambda i: ctx.rng(s, 0, i), pos, int(w.neurons), int(w.distant), w.amplitude_uv,
                             w.rate_hz, w.narrow_pct / 100, w.burst_pct / 100, w.respond_pct / 100, w.max_dist_um,
                             y_of)
    stim = ctx.stim[(ctx.stim >= t0) & (ctx.stim < t1)] if w.respond_pct > 0 else np.zeros(0)
    shared = processes.slow(ctx.rng(s, 3), dur, 1.5) if w.fluctuation_pct > 0 else None
    drift = processes.walk(ctx.rng(s, 4), dur, max(dur / 20, 1.0)) if w.drift_um > 0 else None
    rows = np.array([c - 1 for c in chans])
    all_rows = np.array([c - 1 for c in ctx.full(s) if not np.isnan(pos[c - 1, 0])], int)
    pre, length = neurons.window(fs)
    truth, total = [], 0
    for nrn in pop:
        op_t = op_m = None
        if net is not None:
            m = neurons.rhythm(nrn, net, ctx.rng(s, 6, nrn.index), network.coupling(lfp_s.settings, pos, nrn.y))
            if shared is not None:
                ft, fm = neurons.fluctuation(shared, ctx.rng(s, 5, nrn.index), dur, w.fluctuation_pct)
                m = m * np.interp(net.t, ft, fm)
            op_t, op_m = neurons.operational(net.t, m)
        elif shared is not None:
            op_t, op_m = neurons.operational(*neurons.fluctuation(shared, ctx.rng(s, 5, nrn.index), dur,
                                                                  w.fluctuation_pct))
        times, level = neurons.train(ctx.rng(s, 1, nrn.index), nrn, t0, t1, w.refractory_ms * 1e-3, op_t, op_m, stim)
        starts = np.round(times * fs).astype(np.int64) - pre
        inside = (starts >= 0) & (starts + length <= ctx.n)               # whole spikes only
        times, level, starts = times[inside], level[inside], starts[inside]
        amps = np.clip(1 + w.jitter_pct / 100 * ctx.rng(s, 2, nrn.index).standard_normal(len(starts)), 0.3, None)
        amps = amps * 0.8 ** np.minimum(level, 3)
        total += len(starts)
        if nrn.index < neurons.FAR and len(all_rows):
            r = neurons.footprint(nrn, pos[all_rows], 0.0, w.half_um)
            best = int(np.argmin(r))
            truth.append({"neuron": nrn.index, "type": "narrow" if nrn.narrow else "broad",
                          "x_um": round(nrn.x, 1), "y_um": round(nrn.y, 1), "z_um": round(nrn.z, 1),
                          "spikes": int(len(starts)), "rate_hz": round(len(starts) / max(t1 - t0, 1e-9), 3),
                          "bursting": bool(nrn.bursty), "responds": bool(nrn.responds),
                          "best_channel": int(all_rows[best] + 1),
                          "trough_uv": round(float(nrn.amp * neurons.scale(r[best], w.half_um)), 1)})
        near = neurons.reach(nrn, pos, rows, w.drift_um, w.half_um)
        if not len(starts) or not near.any():
            continue
        use_rows = rows[near]
        use = [chans[i] for i in np.flatnonzero(near)]
        bins = (np.round(np.interp(times, *drift) * w.drift_um / neurons.DRIFT_STEP_UM).astype(int)
                if drift is not None else np.zeros(len(starts), int))
        lv = np.minimum(level, 2)
        for bb, q in sorted(set(zip(bins.tolist(), lv.tolist()))):
            sel = (bins == bb) & (lv == q)
            waves = neurons.templates(nrn, fs, pos, use_rows, bb * neurons.DRIFT_STEP_UM, q, w.half_um)
            out.add_waves(use, starts[sel], amps[sel], waves)
    ctx.counts["neuron spikes"] = ctx.counts.get("neuron spikes", 0) + total
    ctx.info.setdefault("neurons", []).extend(truth)


# LFP ---------------------------------------------------------------------------------------------
def render_lfp(k, s, ctx, out, chans):
    w = s.settings
    nyq = min(ctx.fs, lfp.LFP_FS) / 2
    if w.theta_uv > 0 and w.theta_hz + 2 >= nyq:
        ctx.fail(k, s, f"theta at {w.theta_hz:g} Hz (+ its wander) must stay below {nyq:g} Hz.")
    if w.gamma_uv > 0 and w.gamma_hz + 12 >= nyq:
        ctx.fail(k, s, f"gamma at {w.gamma_hz:g} Hz (+ its wander) must stay below {nyq:g} Hz; lower it or raise "
                       "the sampling rate.")
    pos, chans = placed(s, ctx, chans)
    if not chans or out.hi <= out.lo:
        return
    net = network_of(ctx, s)
    fac = ctx.factors(s, chans, w.amp_spread_pct)
    t_l, x = lfp.render(w, lambda *key: ctx.rng(s, *key), pos, [c - 1 for c in chans], [fac[c] for c in chans],
                        ctx.fs, ctx.n / ctx.fs, out.hi, net)
    for i, c in enumerate(chans):
        out.add([c], out.lo, lfp.resample(t_l, x[i], ctx.fs, out.lo, out.hi))
    share = net.state.mean(axis=1)
    ctx.info.setdefault("brain", []).append(
        {"signal": k, "region": w.region, "ripples": int(len(net.ripples)), "spindles": int(len(net.spindles)),
         "down_states_s": round(float(np.sum(net.down > 0.5) * network.DT), 2),
         "time_active_rest_sleep_pct": [round(100 * float(v), 1) for v in share]})


# electrodes --------------------------------------------------------------------------------------
def impedances(s, ctx) -> tuple[dict, list[int]]:
    w = s.settings
    full = ctx.full(s)
    z, bad = electrodes.impedances(lambda c: ctx.rng(s, 1, c), ctx.rng(s, 0), full, w.impedance_kohm,
                                   w.spread_pct, w.broken)
    return dict(zip(full, z.tolist())), bad


def render_electrodes(k, s, ctx, out, chans, apply_gain: bool = True):
    """Thermal + amplifier noise and hum of each contact; first scales what the other signals put on the
    channel by the contact's gain (render() runs this after all other signals)."""
    w = s.settings
    z, bad = impedances(s, ctx)
    if apply_gain and w.attenuate:
        for c, g in zip(chans, electrodes.gain([z[c] for c in chans])):
            out.data[out.row[c]] *= np.float32(g)
    rms = np.sqrt(electrodes.thermal_uv([z[c] for c in chans], ctx.fs) ** 2 + w.amp_noise_uv ** 2)
    for c, r in zip(chans, rms):
        if r > 0 and out.hi > out.lo:
            out.add([c], 0, ctx.rng(s, 2, c).standard_normal(out.hi) * r)
    if w.hum_uv > 0 and w.line_hz < ctx.fs / 2:
        phases = ctx.rng(s, 3).uniform(0, 2 * np.pi, electrodes.HUM_HARMONICS)
        for c0 in range(out.lo, out.hi, CHUNK):
            m = min(CHUNK, out.hi - c0)
            y = electrodes.hum((c0 + np.arange(m)) / ctx.fs, w.line_hz, phases, ctx.fs)
            for c in chans:
                out.add([c], c0, y * (w.hum_uv * z[c] / w.impedance_kohm))
    ctx.info.setdefault("electrodes", []).append(
        {"signal": k, "impedance_kohm": [[c, round(v, 1)] for c, v in z.items()], "broken": bad,
         "noise_uv_rms": [[c, round(float(np.sqrt(electrodes.thermal_uv(v, ctx.fs) ** 2 + w.amp_noise_uv ** 2)), 2)]
                          for c, v in z.items()]})


# nerve / muscle units ----------------------------------------------------------------------------
def render_peripheral(k, s, ctx, out, chans):
    w = s.settings
    pos, chans = placed(s, ctx, chans)
    if not chans:
        return
    fs = ctx.fs
    a, b = ctx.span(w)
    t0, t1 = a / fs, b / fs
    if w.activity == SAME_AS_FIRST:
        mv = movement(ctx) or _own_movement(ctx, dataclasses.replace(s, settings=dataclasses.replace(
            w, activity=peripheral.BOUTS)))
    else:
        mv = _own_movement(ctx, s)
    rows = np.array([c - 1 for c in chans])
    truth, total = [], 0
    for u in peripheral.units(lambda i: ctx.rng(s, 0, i), pos, w):
        times = peripheral.train(ctx.rng(s, 1, u.index), u, w, mv[0], mv[1], t0, t1)
        pre, waves = peripheral.templates(u, w, fs, pos, rows)
        starts = np.round(times * fs).astype(np.int64) - pre
        starts = starts[(starts >= 0) & (starts + waves.shape[1] <= ctx.n)]
        amps = np.clip(1 + w.jitter_pct / 100 * ctx.rng(s, 2, u.index).standard_normal(len(starts)), 0.3, None)
        out.add_waves(chans, starts, amps, waves)
        total += len(starts)
        truth.append({"unit": u.index, "source": "nerve" if w.source == peripheral.NERVE else "muscle",
                      "spikes": int(len(starts)), "recruited_at": round(u.threshold, 2),
                      "peak_uv": round(float(np.abs(waves).max()) if waves.size else 0.0, 1),
                      **({"velocity_m_s": round(u.velocity, 1)} if w.source == peripheral.NERVE else {})})
    ctx.counts["unit spikes"] = ctx.counts.get("unit spikes", 0) + total
    ctx.info.setdefault("units", []).extend(truth)


# body artifacts ----------------------------------------------------------------------------------
def render_body(k, s, ctx, out, chans):
    w = s.settings
    fs, dur = ctx.fs, ctx.n / ctx.fs
    fac = ctx.factors(s, chans, w.amp_spread_pct)
    mv = movement(ctx) or body.own_movement(ctx.rng(s, 5), w.moves_per_min, dur)
    if w.heart_uv > 0:
        pre, wave = body.ecg(fs, w.heart_bpm)
        starts = np.round(body.beats(ctx.rng(s, 1), w.heart_bpm, dur) * fs).astype(np.int64) - pre
        for c in chans:
            out.add_at([c], starts, wave * (w.heart_uv * fac[c]))
    breath = body.breathing_phase(ctx.rng(s, 2), w.breath_per_min, dur) if w.breath_uv > 0 else None
    phases = ctx.rng(s, 8).uniform(0, 2 * np.pi, electrodes.HUM_HARMONICS)
    for c0 in range(out.lo, out.hi, CHUNK):
        m = min(CHUNK, out.hi - c0)
        t = (c0 + np.arange(m)) / fs
        y = np.zeros(m)
        if breath is not None:
            y += w.breath_uv * body.breathing(t, *breath)
        if w.moving_hum_uv > 0 and w.line_hz < fs / 2:
            y += w.moving_hum_uv * np.interp(t, *mv) * body.moving_hum(t, w.line_hz, phases, fs)
        if breath is not None or w.moving_hum_uv > 0:
            for c in chans:
                out.add([c], c0, y * fac[c])
    if w.emg_uv > 0 and out.hi > out.lo:
        e = body.emg(ctx.rng(s, 3), out.hi, fs) * np.interp(np.arange(out.hi) / fs, *mv) * w.emg_uv
        for c in chans:
            out.add([c], 0, e * fac[c])
    if w.motion_uv > 0:
        for i, at in enumerate(body.onsets(*mv)):
            r = ctx.rng(s, 4, i)
            wave = body.motion(r, fs) * w.motion_uv * r.choice([-1.0, 1.0]) * float(np.exp(0.4 * r.standard_normal()))
            sizes = r.uniform(0.3, 1.5, ctx.n_ch)
            for c in chans:
                out.add([c], int(round(at * fs)), wave * (sizes[c - 1] * fac[c]))
    ctx.info.setdefault("body", []).append({"signal": k, "movement_s": round(float(np.sum(mv[1] > 0.5) *
                                                                                    (mv[0][1] - mv[0][0])), 2)})


# amplifier / ADC ---------------------------------------------------------------------------------
def render_amplifier(k, s, ctx, out, chans):
    if out.lo != 0:                                   # the filters need the recording from its start
        return
    res = chain.apply(out.data, [out.row[c] for c in chans], chans, s.settings, ctx.fs,
                      lambda c, part: ctx.rng(s, part, c), ctx.n / ctx.fs,
                      all_channels=set(chans) == set(ctx.full(s)))
    for note in res["notes"]:
        warn(f"{ctx.block}: {s.kind}: {note}.")
    ctx.counts["clipped samples"] = ctx.counts.get("clipped samples", 0) + res["clipped"]


RENDER = {NEURONS: render_neurons, LFP_BG: render_lfp, ELECTRODES: render_electrodes, PERIPHERAL: render_peripheral,
          BODY: render_body, AMPLIFIER: render_amplifier}


# names / preview -----------------------------------------------------------------------------------
def summary(kind: str, w) -> str:
    if kind == NEURONS:
        far = f" + {w.distant} distant" if w.distant else ""
        return f"{w.neurons} neurons{far}, ~{w.rate_hz:g} Hz, {w.amplitude_uv:g} µV" + (
            f", drift {w.drift_um:g} µm" if w.drift_um > 0 else "")
    if kind == LFP_BG:
        parts = [] if w.region == network.GENERIC else [w.region.split(" (")[0]]
        states = [n for n, v in (("active", w.active_pct), ("rest", w.rest_pct), ("sleep", w.sleep_pct)) if v > 0]
        if states != ["active"]:
            parts.append(" / ".join(states))
        parts += [f"1/f {w.rms_uv:g} µV"] if w.rms_uv > 0 else []
        parts += [f"θ {w.theta_hz:g} Hz {w.theta_uv:g} µV"] if w.theta_uv > 0 and w.active_pct > 0 else []
        parts += [f"γ {w.gamma_hz:g} Hz {w.gamma_uv:g} µV"] if w.gamma_uv > 0 else []
        return ", ".join(parts) or "nothing (all 0)"
    if kind == ELECTRODES:
        text = f"{w.impedance_kohm:g} kΩ ±{w.spread_pct:g} %"
        text += f", {w.broken} broken" if w.broken else ""
        return text + (f", {w.line_hz:g} Hz hum {w.hum_uv:g} µV" if w.hum_uv > 0 else "")
    if kind == PERIPHERAL:
        what = "nerve fibres" if w.source == peripheral.NERVE else "motor units"
        move = "with the first" if w.activity == SAME_AS_FIRST else w.activity.lower()
        return f"{w.units} {what}, {w.amplitude_uv:g} µV, up to {w.rate_hz:g} Hz, {move}"
    if kind == BODY:
        parts = [f"heart {w.heart_bpm:g}/min"] if w.heart_uv > 0 else []
        parts += [f"breath {w.breath_per_min:g}/min"] if w.breath_uv > 0 else []
        parts += ["EMG"] if w.emg_uv > 0 else []
        parts += ["motion"] if w.motion_uv > 0 else []
        return ", ".join(parts) or "nothing (all 0)"
    if kind == AMPLIFIER:
        band = f"{w.highpass_hz:g} Hz–{w.lowpass_hz:g} Hz" if w.lowpass_hz > 0 else f"from {w.highpass_hz:g} Hz"
        adc = f", ±{w.range_mv:g} mV" if w.range_mv > 0 else ""
        return f"{band}{adc}, {w.bit_uv:g} µV/bit" + (f", crosstalk {w.crosstalk_pct:g} %" if w.crosstalk_pct else "")
    return ""


def preview_span(kind: str, w, duration: float) -> tuple[float, float] | None:
    """(start, length) of the preview of a realistic kind (None = not one)."""
    if kind == NEURONS:
        return w.start_s, 0.5
    if kind == LFP_BG:
        several = sum(v > 0 for v in (w.active_pct, w.rest_pct, w.sleep_pct)) > 1
        return 0.0, min(duration, 4 * w.bout_s) if several else 3.0
    if kind == ELECTRODES:
        return 0.0, 0.25
    if kind == PERIPHERAL:
        return w.start_s, 8.0
    if kind == BODY:
        return 0.0, 5.0
    if kind == AMPLIFIER:
        return 0.0, 2.0
    return None
