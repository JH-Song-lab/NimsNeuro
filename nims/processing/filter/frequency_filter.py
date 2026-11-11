"""Block: Frequency filter — band-pass, high-pass or low-pass, with a choice of filter design.

Type
  * Band-pass: keeps Low cut .. High cut. A High cut at or above Nyquist is left out (high-pass only,
    with a warning), so the spike-band default 300–6000 Hz also works on recordings below 12 kHz.
  * High-pass: removes everything below Low cut.
  * Low-pass: removes everything above High cut.

Design (only the settings the chosen design needs are shown)
  * Butterworth (default): flattest pass band, no ripple. Cutoff = the −3 dB point.
  * Bessel: gentlest roll-off but the least ringing / overshoot after a spike or a step (keeps the
    waveform shape best), e.g. the lab's Bessel order 1, 150–1000 Hz. Cutoff = the −3 dB point
    (scipy norm="mag"); order 1 is the same filter as Butterworth order 1.
  * Chebyshev I: steeper roll-off, at the price of a ripple of up to "Pass-band ripple (dB)" in the
    pass band. Cutoff = where the gain leaves the ripple band.
  * Chebyshev II: steep roll-off, flat pass band, ripple in the stop band, which is attenuated by at
    least "Stop-band attenuation (dB)". Cutoff = where the stop band (that attenuation) begins.
  * Elliptic: the steepest roll-off for a given order: ripple in both bands (both settings).
    Cutoff = the pass-band edge.
  * FIR (window method): a linear-phase FIR filter (scipy.signal.firwin) of a given length, set either
    as the number of taps or as the transition width in Hz (the length is then estimated for the
    chosen window: Hamming ≈ 3.3·fs/width, Hann 3.1, Blackman 5.5; Kaiser uses scipy.signal.kaiserord
    with the stop-band attenuation). The number of taps is always made odd. Cutoff = the −6 dB point.
    No feedback, so it never rings on forever and is always stable, but long filters are slower.
The IIR designs (all but FIR) use second-order sections (SOS), which stay stable at high orders.
For band-pass the filter has twice the chosen order (one set of poles per edge), as in scipy / MATLAB.

Zero phase (default) runs an IIR filter forwards and backwards (sosfiltfilt: no delay, the order is
effectively doubled). An FIR filter has a constant delay of (taps − 1) / 2 samples, so zero phase
just shifts the output back by that delay (one pass: the response is not squared). Off = causal
(sosfilt / one FIR pass), as the legacy app's Highpass / Lowpass (b/a + lfilter, 1st order): it
delays the signal and changes the spike shape.

Older workspaces: blocks saved before the design choice existed load as Butterworth and give exactly
the same result. "Bandpass", "Highpass" and "Lowpass" blocks load as this block with their settings
(Highpass / Lowpass keep their legacy defaults: 1st order, causal).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from nims.core.params import param, result_dict
from nims.core.registry import PARAM_UPGRADES, RENAMED, processor
from nims.core.warnings import warn
from nims.data import SignalData
from nims.processing._common import per_channel

BLOCK_NAME = "Frequency filter"
BAND, HIGH, LOW = "Band-pass", "High-pass", "Low-pass"
BUTTER, BESSEL, CHEBY1, CHEBY2, ELLIP, FIR = (
    "Butterworth", "Bessel", "Chebyshev I", "Chebyshev II", "Elliptic", "FIR (window method)")
DESIGNS = [BUTTER, BESSEL, CHEBY1, CHEBY2, ELLIP, FIR]
BY_TAPS, BY_WIDTH = "Number of taps", "Transition width"
WINDOWS = ["Hamming", "Hann", "Blackman", "Kaiser"]
# transition width ≈ k · fs / taps (main-lobe width of the window; Oppenheim & Schafer, Smith)
WINDOW_K = {"Hamming": 3.3, "Hann": 3.1, "Blackman": 5.5}
MAX_TAPS = 1_000_001


# Settings that do not apply to the chosen design are "view-only" for the cache: changing them does
# not make results out of date, and a Butterworth block has exactly the result key it had before the
# design choice existed (so cached results of older workspaces stay valid).
def _uses_ripple(p) -> bool:
    return p.design in (CHEBY1, ELLIP)


def _uses_stop(p) -> bool:
    return p.design in (CHEBY2, ELLIP) or (p.design == FIR and p.window == "Kaiser")


@dataclass
class FrequencyFilterParams:
    mode: str = param(BAND, label="Type", choices=[BAND, HIGH, LOW])
    design: str = param(BUTTER, label="Design", choices=DESIGNS, view=lambda p: p.design == BUTTER,
                        help="Butterworth: flat pass band (default). Bessel: least ringing, keeps spike shape. "
                             "Chebyshev / Elliptic: steeper, with ripple. FIR: linear phase, no feedback.")
    low: float = param(300.0, label="Low cut (Hz)", min=0.001, decimals=3,
                       help="Frequencies below are removed", show=lambda p: p.mode != LOW)
    high: float = param(6000.0, label="High cut (Hz)", min=0.001, decimals=3,
                        help="Frequencies above are removed", show=lambda p: p.mode != HIGH)
    order: int = param(4, label="Order", min=1, max=12, show=lambda p: p.design != FIR,
                       view=lambda p: p.design == FIR)
    ripple_db: float = param(1.0, label="Pass-band ripple (dB)", min=0.01, max=20.0, decimals=2,
                             help="Largest dip of the gain inside the pass band", show=_uses_ripple,
                             view=lambda p: not _uses_ripple(p))
    stop_db: float = param(40.0, label="Stop-band attenuation (dB)", min=1.0, max=200.0, decimals=1,
                           help="Smallest attenuation in the stop band (40 dB = 1/100 of the amplitude)",
                           show=_uses_stop, view=lambda p: not _uses_stop(p))
    fir_by: str = param(BY_TAPS, label="FIR length by", choices=[BY_TAPS, BY_WIDTH],
                        show=lambda p: p.design == FIR, view=lambda p: p.design != FIR)
    fir_taps: int = param(501, label="Number of taps", min=3, max=MAX_TAPS,
                          help="Filter length in samples (made odd). Longer = sharper edges, slower",
                          show=lambda p: p.design == FIR and p.fir_by == BY_TAPS,
                          view=lambda p: not (p.design == FIR and p.fir_by == BY_TAPS))
    fir_width: float = param(50.0, label="Transition width (Hz)", min=0.001, decimals=3,
                             help="Width of the slope between pass band and stop band. Narrower = longer filter",
                             show=lambda p: p.design == FIR and p.fir_by == BY_WIDTH,
                             view=lambda p: not (p.design == FIR and p.fir_by == BY_WIDTH))
    window: str = param("Hamming", label="Window", choices=WINDOWS, show=lambda p: p.design == FIR,
                        view=lambda p: p.design != FIR,
                        help="Hamming (default) / Hann: general use. Blackman: more attenuation, wider slope. "
                             "Kaiser: attenuation set by 'Stop-band attenuation'")
    zero_phase: bool = param(True, label="Zero phase (filtfilt)",
                             help="Off = causal filter, as in the legacy app (delays and reshapes spikes)")


def check_edges(fs: float, low: float, high: float):
    """Readable ValueError for impossible edges (0 = that edge off)."""
    nyq = fs / 2
    for name, f in (("Low cut", low), ("High cut", high)):
        if f >= nyq:
            raise ValueError(f"{name} {f:g} Hz must be below Nyquist ({nyq:g} Hz).")
    if low > 0 and high > 0 and low >= high:
        raise ValueError(f"Low cut ({low:g} Hz) must be below High cut ({high:g} Hz).")


def _band(low: float, high: float):
    """(btype, Wn) for the edges, or None when both are 0."""
    if low > 0 and high > 0:
        return "bandpass", [low, high]
    if low > 0:
        return "highpass", low
    if high > 0:
        return "lowpass", high
    return None


def butter_sos(fs: float, low: float, high: float, order: int):
    """Butterworth SOS: band-pass with both edges, high-pass with only `low`, low-pass with only `high`
    (0 = that edge off); None when both are 0. Raises a readable ValueError for impossible edges."""
    check_edges(fs, low, high)
    band = _band(low, high)
    if band is None:
        return None
    return signal.butter(order, band[1], btype=band[0], fs=fs, output="sos")


def iir_sos(design: str, fs: float, low: float, high: float, order: int, ripple_db: float = 1.0,
            stop_db: float = 40.0):
    """SOS of an IIR design (Butterworth, Bessel, Chebyshev I / II, Elliptic); edges as butter_sos."""
    if design == BUTTER:
        return butter_sos(fs, low, high, order)
    check_edges(fs, low, high)
    band = _band(low, high)
    if band is None:
        return None
    btype, wn = band
    kw = dict(btype=btype, fs=fs, output="sos")
    if design == BESSEL:
        return signal.bessel(order, wn, norm="mag", **kw)
    if design == CHEBY1:
        return signal.cheby1(order, ripple_db, wn, **kw)
    if design == CHEBY2:
        return signal.cheby2(order, stop_db, wn, **kw)
    if design == ELLIP:
        return signal.ellip(order, ripple_db, stop_db, wn, **kw)
    raise ValueError(f"Unknown filter design '{design}'. Use one of: {', '.join(DESIGNS)}")


def fir_taps(fs: float, by: str, taps: int, width: float, window: str, stop_db: float) -> int:
    """Odd number of taps: given directly, or estimated from the transition width for the window."""
    if by == BY_WIDTH:
        if width <= 0:
            raise ValueError("Set the transition width above 0 Hz.")
        if window == "Kaiser":
            taps = signal.kaiserord(stop_db, width / (fs / 2))[0]
        else:
            taps = int(np.ceil(WINDOW_K[window] * fs / width))
    taps = max(3, int(taps))
    taps += 1 - taps % 2
    if taps > MAX_TAPS:
        raise ValueError(f"The FIR filter would need {taps} taps (more than {MAX_TAPS}): "
                         "use a wider transition width or an IIR design.")
    return taps


def fir_kernel(fs: float, low: float, high: float, taps: int, window: str, stop_db: float = 40.0):
    """Linear-phase FIR taps (firwin, odd length) for the edges (0 = that edge off); None when both are 0."""
    check_edges(fs, low, high)
    band = _band(low, high)
    if band is None:
        return None
    btype, wn = band
    win = ("kaiser", signal.kaiser_beta(stop_db)) if window == "Kaiser" else window.lower()
    return signal.firwin(taps, wn, window=win, pass_zero=btype == "lowpass", fs=fs)


def fir_apply(h: np.ndarray, data: np.ndarray, zero_phase: bool) -> np.ndarray:
    """Filter each channel with FIR taps h (FFT convolution). Causal = lfilter(h, 1) (zero initial
    state); zero phase = the same pass shifted back by the (taps − 1) / 2 delay, with odd-reflected
    edges so the ends do not drop towards 0."""
    n, delay = data.shape[-1], (len(h) - 1) // 2
    if n == 0:
        return np.zeros(data.shape, np.float32)

    def causal(row):
        return signal.oaconvolve(row, h, mode="full")[:n]

    def centred(row):
        pad = min(delay, n - 1)
        xp = np.pad(row, (pad, pad), mode="reflect", reflect_type="odd") if pad > 0 else row
        return signal.oaconvolve(xp, h, mode="full")[pad + delay: pad + delay + n]
    return per_channel(data, centred if zero_phase else causal)


@processor(BLOCK_NAME, inputs={"in": SignalData}, outputs={"out": SignalData},
           params=FrequencyFilterParams, category="Filter")
def frequency_filter(p: FrequencyFilterParams, **inputs) -> SignalData:
    """Band-pass / high-pass / low-pass filter: Butterworth (default), Bessel, Chebyshev I / II, Elliptic
    or FIR (zero phase by default)."""
    x: SignalData = inputs["in"]
    if p.design not in DESIGNS:
        raise ValueError(f"Unknown filter design '{p.design}'. Use one of: {', '.join(DESIGNS)}")
    low = p.low if p.mode != LOW else 0.0
    high = p.high if p.mode != HIGH else 0.0
    if p.mode == BAND and high >= x.fs / 2 and 0 < low < x.fs / 2:
        warn(f"High cut {high:g} Hz is at or above Nyquist ({x.fs / 2:g} Hz): high-pass only.")
        high = 0.0
    if (low if p.mode != LOW else high) <= 0:
        raise ValueError("Set the cutoff frequency above 0 Hz.")
    step = {"op": BLOCK_NAME, **result_dict(p)}
    if p.design == FIR:
        taps = fir_taps(x.fs, p.fir_by, p.fir_taps, p.fir_width, p.window, p.stop_db)
        h = fir_kernel(x.fs, low, high, taps, p.window, p.stop_db)
        if taps > x.n_samples:
            warn(f"The FIR filter ({taps} taps) is longer than the signal ({x.n_samples} samples): "
                 "the whole output is affected by the edges.")
        y = fir_apply(h, x.data, p.zero_phase)
        return x.derive(y, dict(step, taps_used=taps))
    sos = iir_sos(p.design, x.fs, low, high, p.order, p.ripple_db, p.stop_db)
    run = signal.sosfiltfilt if p.zero_phase else signal.sosfilt
    y = run(sos, x.data, axis=-1).astype(np.float32, copy=False)
    return x.derive(y, step)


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
