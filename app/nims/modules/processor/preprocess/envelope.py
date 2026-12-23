"""Block: Envelope — the amplitude envelope of each channel (typical for EMG).

Methods
  * Rectify |x|: absolute value of every sample (full-wave rectification).
  * RMS (moving window): square root of the mean of x² over a centred window of `window` ms.
  * Rectify + low-pass: |x| smoothed by a zero-phase Butterworth low-pass at `cutoff` Hz (linear
    envelope). Small negative overshoots of the filter are clipped to 0.

"Remove mean first" subtracts each channel's mean (a DC offset would otherwise dominate the
envelope); for EMG a high-pass / band-pass filter before this block is usually better.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d

from nims.api import signal_bytes
from nims.api import SignalData, param, processor, to_dict, warn
from nims.modlib.internal.common import on_finite_runs, per_channel


BLOCK_NAME = "Envelope"
RECTIFY = "Rectify |x|"
RMS = "RMS (moving window)"
LOWPASS = "Rectify + low-pass"


@dataclass
class EnvelopeParams:
    method: str = param(RMS, label="Method", choices=[RECTIFY, RMS, LOWPASS])
    window_ms: float = param(50.0, label="Window (ms)", min=0.1, decimals=2, help="RMS: moving window length",
                             show=lambda p: p.method == RMS)
    cutoff_hz: float = param(10.0, label="Low-pass cutoff (Hz)", min=0.01, decimals=2,
                             help="Rectify + low-pass: smoothing cutoff (lower = smoother)",
                             show=lambda p: p.method == LOWPASS)
    order: int = param(4, label="Low-pass order", min=1, max=8, show=lambda p: p.method == LOWPASS)
    remove_mean: bool = param(True, label="Remove mean first", help="Subtract each channel's mean before rectifying")


def memory(p: EnvelopeParams, inputs) -> int:
    """Bytes needed: the result and one channel's float64 work (more with the low-pass filter)."""
    x = inputs.get("in")
    if p.method == "Rectify + low-pass":
        return int(1.2 * signal_bytes(x)) + 40 * x.n_samples
    return 2 * signal_bytes(x) + 35 * x.n_samples


@processor(BLOCK_NAME, inputs={"in": SignalData}, outputs={"out": SignalData}, params=EnvelopeParams, memory=memory)
def envelope(p: EnvelopeParams, **inputs) -> SignalData:
    """Amplitude envelope per channel: rectified, moving RMS, or rectified and low-pass filtered."""
    x: SignalData = inputs["in"]
    if x.n_samples == 0:
        raise ValueError("Empty signal.")
    pre = (lambda r: r - r.mean()) if p.remove_mean else (lambda r: r)
    if p.method == RECTIFY:
        fn = lambda r: np.abs(pre(r))  # noqa: E731
    elif p.method == RMS:
        size = max(1, int(round(p.window_ms * x.fs / 1000.0)))
        if size > x.n_samples:
            warn("RMS window longer than the recording.")
        fn = lambda r: np.sqrt(np.maximum(uniform_filter1d(pre(r) ** 2, size, mode="nearest"), 0))  # noqa: E731
    else:
        if p.cutoff_hz >= x.fs / 2:
            raise ValueError(f"Low-pass cutoff {p.cutoff_hz:g} Hz must be below Nyquist ({x.fs / 2:g} Hz).")
        sos = signal.butter(p.order, p.cutoff_hz, btype="lowpass", fs=x.fs, output="sos")
        pad = 3 * (2 * len(sos) + 1)   # at most the stretch's length - 1 (stretches between non-numbers)
        fn = lambda r: np.maximum(signal.sosfiltfilt(sos, np.abs(pre(r)), padlen=min(len(r) - 1, pad)), 0)  # noqa: E731
    return x.derive(per_channel(x.data, lambda r: on_finite_runs(r, fn)), {"op": BLOCK_NAME, **to_dict(p)})
