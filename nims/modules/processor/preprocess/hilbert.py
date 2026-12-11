"""Block: Hilbert (amplitude & phase) — instantaneous amplitude and phase of each channel.

Optionally band-pass filters first (zero-phase Butterworth; `Low` / `High` = 0 switches that side
off), then computes the analytic signal x + i·H(x) with the FFT-based Hilbert transform.

Outputs (both continuous signals with the same channels)
  * amplitude: |analytic signal| (the envelope of the band), in the input unit.
  * phase: angle of the analytic signal in radians (-π..π; 0 = peak, ±π = trough).

Phase is only meaningful for a narrow band (e.g. theta 4–8 Hz), so set a band unless the input is
already filtered. The first and last cycles are affected by edge effects.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import fft, signal

from nims.api import signal_bytes
from nims.api import SignalData, param, processor, to_dict
from nims.modlib.internal.common import on_finite_runs
from nims.modlib.internal.filters import butter_sos


BLOCK_NAME = "Hilbert (amplitude & phase)"


@dataclass
class HilbertParams:
    low: float = param(0.0, label="Low (Hz)", min=0.0, decimals=2, help="Band low edge (0 = no high-pass)")
    high: float = param(0.0, label="High (Hz)", min=0.0, decimals=2, help="Band high edge (0 = no low-pass)")
    order: int = param(4, label="Filter order", min=1, max=10)


def memory(p: HilbertParams, inputs) -> int:
    """Bytes needed: amplitude and phase (float32) and one channel's analytic signal (complex) at a time."""
    x = inputs.get("in")
    return int(2.2 * signal_bytes(x)) + 60 * x.n_samples


@processor(BLOCK_NAME, inputs={"in": SignalData}, outputs={"amplitude": SignalData, "phase": SignalData},
           params=HilbertParams, memory=memory)
def hilbert(p: HilbertParams, **inputs) -> dict:
    """Band-pass (optional) and Hilbert transform: instantaneous amplitude and phase (radians)."""
    x: SignalData = inputs["in"]
    n = x.n_samples
    if n < 2:
        raise ValueError("Signal too short for the Hilbert transform.")
    sos = butter_sos(x.fs, p.low, p.high, p.order)
    amp = np.zeros((x.n_channels, n), np.float32)
    phase = np.zeros((x.n_channels, n), np.float32)

    def analytic(r: np.ndarray) -> np.ndarray:
        """Band-passed analytic signal of one stretch without non-numbers."""
        if sos is not None:
            r = signal.sosfiltfilt(sos, r, padlen=min(len(r) - 1, 3 * (2 * len(sos) + 1)))
        return signal.hilbert(r, N=fft.next_fast_len(len(r)))[:len(r)]

    for i in range(x.n_channels):
        z = on_finite_runs(np.asarray(x.data[i], np.float64), analytic, dtype=np.complex128)   # NaN stays NaN
        amp[i] = np.abs(z)
        phase[i] = np.angle(z)
    step = {"op": BLOCK_NAME, **to_dict(p)}
    return {"amplitude": x.derive(amp, dict(step, output="amplitude")),
            "phase": x.derive(phase, dict(step, output="phase (rad)"), unit="rad", channel_units={})}
