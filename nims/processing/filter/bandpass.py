"""Block: Butterworth band-pass (second-order sections, zero phase by default)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from nims.core.params import param, to_dict
from nims.core.registry import processor
from nims.data import SignalData


@dataclass
class BandpassParams:
    low: float = param(300.0, label="Low cut (Hz)", min=0.0, help="0 = no high-pass")
    high: float = param(6000.0, label="High cut (Hz)", min=0.0, help="0 = no low-pass")
    order: int = param(4, label="Order", min=1, max=12)
    zero_phase: bool = param(True, label="Zero phase (filtfilt)")


@processor("Bandpass", inputs={"in": SignalData}, outputs={"out": SignalData},
           params=BandpassParams, category="Filter")
def bandpass(p: BandpassParams, **inputs) -> SignalData:
    """Butterworth band/high/low-pass filter (SOS form, stable at high orders)."""
    x: SignalData = inputs["in"]
    nyq = x.fs / 2
    lo = p.low if 0 < p.low < nyq else None
    hi = p.high if 0 < p.high < nyq else None
    if lo and hi:
        sos = signal.butter(p.order, [lo, hi], btype="bandpass", fs=x.fs, output="sos")
    elif lo:
        sos = signal.butter(p.order, lo, btype="highpass", fs=x.fs, output="sos")
    elif hi:
        sos = signal.butter(p.order, hi, btype="lowpass", fs=x.fs, output="sos")
    else:
        raise ValueError("Both cutoffs are disabled or above Nyquist.")
    f = signal.sosfiltfilt if p.zero_phase else signal.sosfilt
    y = f(sos, x.data, axis=-1).astype(np.float32, copy=False)
    return x.derive(y, {"op": "Bandpass", **to_dict(p)})
