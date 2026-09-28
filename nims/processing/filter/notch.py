"""Block: IIR notch at the line frequency and its harmonics. Legacy UItest.notchFilter."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from nims.core.params import param, to_dict
from nims.core.registry import processor
from nims.data import SignalData


@dataclass
class NotchParams:
    freq: float = param(60.0, label="Frequency (Hz)", choices=[50.0, 60.0])
    harmonics: int = param(1, label="Harmonics", min=1, max=20)
    q: float = param(30.0, label="Q factor", min=1.0)
    zero_phase: bool = param(False, label="Zero phase (filtfilt)",
                             help="Off = causal lfilter, as in the legacy app")


@processor("Notch", inputs={"in": SignalData}, outputs={"out": SignalData},
           params=NotchParams, category="Filter")
def notch(p: NotchParams, **inputs) -> SignalData:
    """IIR notch at freq × 1..harmonics (stops at Nyquist)."""
    x: SignalData = inputs["in"]
    nyquist = x.fs / 2
    y = x.data
    run = signal.filtfilt if p.zero_phase else signal.lfilter
    for h in range(1, p.harmonics + 1):
        f0 = p.freq * h
        if f0 >= nyquist:
            break
        b, a = signal.iirnotch(f0, p.q, x.fs)
        y = run(b, a, y, axis=-1)
    return x.derive(np.asarray(y, np.float32), {"op": "Notch", **to_dict(p)})
