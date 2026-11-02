"""Block: Frequency filter — Butterworth band-pass, high-pass or low-pass (second-order sections).

Type
  * Band-pass: keeps Low cut .. High cut. A High cut at or above Nyquist is left out (high-pass only,
    with a warning), so the spike-band default 300–6000 Hz also works on recordings below 12 kHz.
  * High-pass: removes everything below Low cut.
  * Low-pass: removes everything above High cut.

Zero phase (default) runs the filter forwards and backwards (sosfiltfilt: no delay, the order is
effectively doubled). Off = causal (sosfilt), as the legacy app's Highpass / Lowpass (b/a + lfilter,
1st order): it delays the signal and changes the spike shape.

Older workspaces: "Bandpass", "Highpass" and "Lowpass" blocks load as this block with their settings
(Highpass / Lowpass keep their legacy defaults: 1st order, causal).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from nims.core.params import param, to_dict
from nims.core.registry import PARAM_UPGRADES, RENAMED, processor
from nims.core.warnings import warn
from nims.data import SignalData

BLOCK_NAME = "Frequency filter"
BAND, HIGH, LOW = "Band-pass", "High-pass", "Low-pass"


@dataclass
class FrequencyFilterParams:
    mode: str = param(BAND, label="Type", choices=[BAND, HIGH, LOW])
    low: float = param(300.0, label="Low cut (Hz)", min=0.001, decimals=3,
                       help="Frequencies below are removed", show=lambda p: p.mode != LOW)
    high: float = param(6000.0, label="High cut (Hz)", min=0.001, decimals=3,
                        help="Frequencies above are removed", show=lambda p: p.mode != HIGH)
    order: int = param(4, label="Order", min=1, max=12)
    zero_phase: bool = param(True, label="Zero phase (filtfilt)",
                             help="Off = causal filter, as in the legacy app (delays and reshapes spikes)")


def butter_sos(fs: float, low: float, high: float, order: int):
    """Butterworth SOS: band-pass with both edges, high-pass with only `low`, low-pass with only `high`
    (0 = that edge off); None when both are 0. Raises a readable ValueError for impossible edges."""
    nyq = fs / 2
    for name, f in (("Low cut", low), ("High cut", high)):
        if f >= nyq:
            raise ValueError(f"{name} {f:g} Hz must be below Nyquist ({nyq:g} Hz).")
    if low > 0 and high > 0:
        if low >= high:
            raise ValueError(f"Low cut ({low:g} Hz) must be below High cut ({high:g} Hz).")
        return signal.butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    if low > 0:
        return signal.butter(order, low, btype="highpass", fs=fs, output="sos")
    if high > 0:
        return signal.butter(order, high, btype="lowpass", fs=fs, output="sos")
    return None


@processor(BLOCK_NAME, inputs={"in": SignalData}, outputs={"out": SignalData},
           params=FrequencyFilterParams, category="Filter")
def frequency_filter(p: FrequencyFilterParams, **inputs) -> SignalData:
    """Butterworth band-pass / high-pass / low-pass filter (zero phase by default)."""
    x: SignalData = inputs["in"]
    low = p.low if p.mode != LOW else 0.0
    high = p.high if p.mode != HIGH else 0.0
    if p.mode == BAND and high >= x.fs / 2 and 0 < low < x.fs / 2:
        warn(f"High cut {high:g} Hz is at or above Nyquist ({x.fs / 2:g} Hz): high-pass only.")
        high = 0.0
    if (low if p.mode != LOW else high) <= 0:
        raise ValueError("Set the cutoff frequency above 0 Hz.")
    sos = butter_sos(x.fs, low, high, p.order)
    run = signal.sosfiltfilt if p.zero_phase else signal.sosfilt
    y = run(sos, x.data, axis=-1).astype(np.float32, copy=False)
    return x.derive(y, {"op": BLOCK_NAME, **to_dict(p)})


# --- older workspaces ------------------------------------------------------------------------------
def _from_bandpass(d: dict) -> dict:
    low, high = float(d.get("low", 300.0)), float(d.get("high", 6000.0))   # 0 = that side off
    mode = BAND if low > 0 and high > 0 else HIGH if low > 0 else LOW if high > 0 else BAND
    return {"mode": mode, "low": low if low > 0 else 300.0, "high": high if high > 0 else 6000.0,
            "order": d.get("order", 4), "zero_phase": d.get("zero_phase", True)}


def _from_legacy(mode: str, default_freq: float):
    def upgrade(d: dict) -> dict:
        freq = d.get("freq", default_freq)
        return {"mode": mode, ("low" if mode == HIGH else "high"): freq,
                "order": d.get("order", 1), "zero_phase": d.get("zero_phase", False)}
    return upgrade


RENAMED.update({"Bandpass": BLOCK_NAME, "Highpass": BLOCK_NAME, "Lowpass": BLOCK_NAME})
PARAM_UPGRADES.update({"Bandpass": _from_bandpass, "Highpass": _from_legacy(HIGH, 200.0),
                       "Lowpass": _from_legacy(LOW, 2000.0)})
