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

from nims.framework.core.params import param, to_dict
from nims.framework.core.registry import processor
from nims.framework.datatype import SignalData
from nims.processing.filter.frequency_filter import butter_sos

from ._shared import CATEGORY

BLOCK_NAME = "Hilbert (amplitude & phase)"


@dataclass
class HilbertParams:
    low: float = param(0.0, label="Low (Hz)", min=0.0, decimals=2, help="Band low edge (0 = no high-pass)")
    high: float = param(0.0, label="High (Hz)", min=0.0, decimals=2, help="Band high edge (0 = no low-pass)")
    order: int = param(4, label="Filter order", min=1, max=10)


@processor(BLOCK_NAME, inputs={"in": SignalData}, outputs={"amplitude": SignalData, "phase": SignalData},
           params=HilbertParams, category=CATEGORY)
def hilbert(p: HilbertParams, **inputs) -> dict:
    """Band-pass (optional) and Hilbert transform: instantaneous amplitude and phase (radians)."""
    x: SignalData = inputs["in"]
    n = x.n_samples
    if n < 2:
        raise ValueError("Signal too short for the Hilbert transform.")
    sos = butter_sos(x.fs, p.low, p.high, p.order)
    nfft = fft.next_fast_len(n)
    amp = np.zeros((x.n_channels, n), np.float32)
    phase = np.zeros((x.n_channels, n), np.float32)
    for i in range(x.n_channels):
        row = np.asarray(x.data[i], np.float64)
        if sos is not None:
            row = signal.sosfiltfilt(sos, row, padlen=min(n - 1, 3 * (2 * len(sos) + 1)))
        z = signal.hilbert(row, N=nfft)[:n]
        amp[i] = np.abs(z)
        phase[i] = np.angle(z)
    step = {"op": BLOCK_NAME, **to_dict(p)}
    return {"amplitude": x.derive(amp, dict(step, output="amplitude")),
            "phase": x.derive(phase, dict(step, output="phase (rad)"))}
