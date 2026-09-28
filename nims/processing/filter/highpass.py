"""Block: Butterworth high-pass. Legacy UItest.butter_highpass (b/a form + lfilter)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from nims.core.params import param, to_dict
from nims.core.registry import processor
from nims.data import SignalData


@dataclass
class HighpassParams:
    freq: float = param(200.0, label="Cutoff (Hz)", min=0.001)
    order: int = param(1, label="Order", min=1, max=8)
    zero_phase: bool = param(False, label="Zero phase (filtfilt)",
                             help="Off = causal lfilter, as in the legacy app (shifts spike shape)")


@processor("Highpass", inputs={"in": SignalData}, outputs={"out": SignalData},
           params=HighpassParams, category="Filter")
def highpass(p: HighpassParams, **inputs) -> SignalData:
    """Butterworth high-pass filter (legacy algorithm)."""
    x: SignalData = inputs["in"]
    if p.freq >= x.fs / 2:
        raise ValueError(f"Cutoff {p.freq} Hz must be below Nyquist ({x.fs / 2:g} Hz).")
    b, a = signal.butter(p.order, p.freq, "high", fs=x.fs)
    y = (signal.filtfilt if p.zero_phase else signal.lfilter)(b, a, x.data, axis=-1)
    return x.derive(np.asarray(y, np.float32), {"op": "Highpass", **to_dict(p)})
