"""The recording chain after the electrodes: what the headstage and ADC do to every channel, in order.

  1. Crosstalk: a little of each channel leaks into its neighbours (channel numbers ± 1, the wires next
     to each other in the connector / cable).
  2. Electrode DC offset (± mV, a fixed polarisation per channel) and a slow baseline drift (a random
     walk: about `drift_uv` µV away after one minute, √2 × after two).
  3. Hardware filters: 1st-order high-pass (removes the offset; 0 = DC-coupled), 3rd-order
     Butterworth low-pass (anti-alias), both causal like analogue filters (phase shifts included).
  4. Gain differs slightly per channel.
  5. ADC: input range (clipping / saturation, e.g. ±6.4 mV) and the step of one bit (0.195 µV).
"""
from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d


def _filter(sos, row: np.ndarray) -> np.ndarray:
    """Causal filter starting in steady state (no start-up transient from the first value)."""
    return signal.sosfilt(sos, row, zi=signal.sosfilt_zi(sos) * row[0])[0]


def apply(data: np.ndarray, rows: list[int], chans: list[int], w, fs: float, rng_of, duration: float,
          all_channels: bool) -> dict:
    """Run the chain in place over data[rows] (the channels `chans`, from sample 0). rng_of(channel, part)
    gives the random numbers. Returns {"clipped": samples at the range limit, "notes": [...]}."""
    notes = []
    n = data.shape[1]
    if w.crosstalk_pct > 0 and all_channels and len(chans) > 1:
        a = np.float32(w.crosstalk_pct / 100.0)
        index = dict(zip(chans, rows))
        prev_c, prev_orig = None, None
        for c in sorted(chans):                      # neighbour c - 1 already changed: use its saved original
            r = index[c]
            orig = data[r].copy()
            if c - 1 in index:
                data[r] += a * (prev_orig if prev_c == c - 1 else data[index[c - 1]])
            if c + 1 in index:
                data[r] += a * data[index[c + 1]]
            prev_c, prev_orig = c, orig
    hp = lp = None
    if w.highpass_hz > 0:
        if w.highpass_hz >= fs / 2:
            notes.append(f"high-pass {w.highpass_hz:g} Hz is not below Nyquist ({fs / 2:g} Hz); skipped")
        else:
            hp = signal.butter(1, w.highpass_hz, "highpass", fs=fs, output="sos")
    if w.lowpass_hz > 0:
        cut = min(w.lowpass_hz, 0.45 * fs)
        lp = signal.butter(3, cut, "lowpass", fs=fs, output="sos")
    t = np.arange(n) / fs
    clipped = 0
    for c, r in zip(chans, rows):
        g = rng_of(c, 0)
        x = data[r].astype(np.float64) + w.offset_mv * 1000.0 * g.uniform(-1, 1)
        if w.drift_uv > 0:
            dt = 0.1
            steps = g.standard_normal(int(np.ceil(duration / dt)) + 2) * np.sqrt(dt / 60.0)
            walk = gaussian_filter1d(np.cumsum(steps), 1.0 / dt, mode="nearest")
            x += w.drift_uv * np.interp(t, np.arange(len(walk)) * dt, walk - walk[0])
        if hp is not None:
            x = _filter(hp, x)
        if lp is not None:
            x = _filter(lp, x)
        x *= 1.0 + w.gain_spread_pct / 100.0 * rng_of(c, 1).uniform(-1, 1)
        if w.range_mv > 0:
            lim = w.range_mv * 1000.0
            clipped += int(np.count_nonzero(np.abs(x) >= lim))
            np.clip(x, -lim, lim, out=x)
        if w.bit_uv > 0:
            x = np.round(x / w.bit_uv) * w.bit_uv
        data[r] = x
    return {"clipped": clipped, "notes": notes}
