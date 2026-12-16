"""Block: Line noise removal — remove mains hum (50 / 60 Hz) and its harmonics.

Methods
  * Notch filter bank (zero phase): one IIR notch (quality `Q`) per harmonic, run forwards and
    backwards (no phase shift). Simple and robust, but it also removes the real signal in a narrow
    band around each harmonic.
  * Notch filter bank (causal): the same notches run forwards only, as the legacy app's Notch
    (iirnotch + lfilter per harmonic); it shifts the phase near the notches.
  * Sinusoid regression (sliding window): like CleanLine, the data is cut into overlapping windows
    (`window` s long, half-window step). In each window a sine and cosine at every harmonic are fitted
    to each channel by least squares and subtracted; neighbouring windows are blended smoothly. Only
    the hum itself is removed, so the spectrum around the harmonics is kept. With "Follow frequency
    drift" the fit also allows the amplitude and phase to change linearly within a window, which
    follows small mains frequency drifts (a few 0.01 Hz).

Harmonics at or above the Nyquist frequency are skipped. In the regression, samples inside bad
intervals are left out of the fit (the hum is still subtracted there). All channels are processed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from nims.api import signal_bytes
from nims.api import SignalData, good_mask, nonfinite_samples, param, processor, progress, to_dict, warn
from nims.modlib.internal.common import per_channel

BLOCK_NAME = "Line noise removal"
NOTCH = "Notch filter bank (zero phase)"
NOTCH_CAUSAL = "Notch filter bank (causal)"
REGRESSION = "Sinusoid regression (sliding window)"
MIN_CLEAN_FRACTION = 0.25   # fit a window on all samples when less than this is clean


@dataclass
class LineNoiseParams:
    freq: float = param(60.0, label="Line frequency (Hz)", choices=[50.0, 60.0])
    harmonics: int = param(3, label="Harmonics", min=1, max=40,
                           help="Number of multiples removed (1 = only the base frequency)")
    method: str = param(REGRESSION, label="Method", choices=[REGRESSION, NOTCH, NOTCH_CAUSAL])
    window_s: float = param(2.0, label="Window (s)", min=0.05, decimals=3,
                            help="Sinusoid regression: length of each fitting window",
                            show=lambda p: p.method == REGRESSION)
    drift: bool = param(True, label="Follow frequency drift",
                        help="Sinusoid regression: let amplitude / phase change within a window",
                        show=lambda p: p.method == REGRESSION)
    q: float = param(35.0, label="Notch Q", min=1.0, decimals=1,
                     help="Notch filter bank: higher = narrower notch", show=lambda p: p.method != REGRESSION)


def harmonic_freqs(base: float, n: int, fs: float) -> list[float]:
    freqs = [base * k for k in range(1, int(n) + 1) if base * k < fs / 2]
    if len(freqs) < int(n):
        warn(f"{int(n) - len(freqs)} harmonic(s) at or above Nyquist ({fs / 2:g} Hz) skipped.")
    if not freqs:
        raise ValueError(f"The line frequency {base:g} Hz is above Nyquist ({fs / 2:g} Hz): nothing to remove.")
    return freqs


def _by_runs(row: np.ndarray, f) -> np.ndarray:
    """f on each stretch of `row` without NaN / inf (a filter would spread one over the rest); those samples stay."""
    ok = np.isfinite(row)
    if ok.all():
        return f(row)
    out = np.array(row, np.float64)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(np.int8), [0]])))
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a >= 2:
            out[a:b] = f(row[a:b])
    return out


def notch_bank(data: np.ndarray, fs: float, freqs: list[float], q: float, zero_phase: bool = True) -> np.ndarray:
    sos = np.concatenate([signal.tf2sos(*signal.iirnotch(f, q, fs)) for f in freqs])
    if not zero_phase:
        return per_channel(data, lambda row: _by_runs(row, lambda r: signal.sosfilt(sos, r)))
    pad = 3 * (2 * len(sos) + 1)
    return per_channel(data, lambda row: _by_runs(
        row, lambda r: signal.sosfiltfilt(sos, r, padlen=max(min(len(r) - 1, pad), 0))))


def fit_line_noise(data: np.ndarray, fs: float, freqs: list[float], window: int, drift: bool,
                   clean: np.ndarray | None = None) -> np.ndarray:
    """(C, n) float32 estimate of the line noise: windowed sinusoid fits blended by overlap-add."""
    c, n = data.shape
    L = max(2, min(n, window))
    hop = max(1, L // 2)
    starts = list(range(0, n - L + 1, hop))
    if starts[-1] + L < n:
        starts.append(n - L)
    taper = np.sin(np.pi * (np.arange(L) + 0.5) / L) ** 2      # sums to 1 at 50% overlap
    tau = (np.arange(L) - (L - 1) / 2) / (L / 2)
    acc = np.zeros((c, n), np.float32)
    wsum = np.zeros(n, np.float64)
    for i, s in enumerate(starts):
        progress(i, len(starts))                     # and Stop stops here
        phase = 2 * np.pi * np.outer((s + np.arange(L)) / fs, freqs)
        cols = [np.cos(phase), np.sin(phase)]
        if drift:
            cols += [tau[:, None] * cols[0], tau[:, None] * cols[1]]
        X = np.column_stack([np.ones(L)] + cols)
        seg = np.asarray(data[:, s:s + L], np.float64).T
        fit = slice(None)
        if clean is not None:
            m = clean[s:s + L]
            if m.mean() >= MIN_CLEAN_FRACTION and not m.all():
                fit = m
        finite = np.isfinite(seg)
        whole = finite.all(axis=0)                   # channels without NaN / inf in this window: fitted together
        if whole.all():
            beta = np.linalg.lstsq(X[fit], seg[fit], rcond=None)[0]
        else:                                        # the others each on their own numbers (none: no estimate)
            beta = np.zeros((X.shape[1], c))
            if whole.any():
                beta[:, whole] = np.linalg.lstsq(X[fit], seg[fit][:, whole], rcond=None)[0]
            rows = np.ones(L, bool) if isinstance(fit, slice) else fit
            for j in np.flatnonzero(~whole):
                use = rows & finite[:, j]
                if use.sum() >= X.shape[1]:
                    beta[:, j] = np.linalg.lstsq(X[use], seg[use, j], rcond=None)[0]
        acc[:, s:s + L] += (X[:, 1:] @ beta[1:]).T * taper
        wsum[s:s + L] += taper
    acc /= wsum.astype(np.float32)
    return acc


def memory(p: LineNoiseParams, inputs) -> int:
    """Bytes needed: the result and one channel's float64 work (the notch filters more than the regression)."""
    x = inputs.get("in")
    if p.method.startswith("Notch"):
        return int(2.1 * signal_bytes(x)) + 30 * x.n_samples
    return int(2.6 * signal_bytes(x)) + 8 * x.n_samples


@processor(BLOCK_NAME, inputs={"in": SignalData}, outputs={"out": SignalData},
           params=LineNoiseParams, memory=memory)
def line_noise(p: LineNoiseParams, **inputs) -> SignalData:
    """Remove 50/60 Hz mains hum and its harmonics (notch filter bank or sliding sinusoid regression)."""
    x: SignalData = inputs["in"]
    if x.n_samples < 3 or x.n_channels == 0:
        raise ValueError("Signal too short for line noise removal.")
    freqs = harmonic_freqs(p.freq, p.harmonics, x.fs)
    if p.method in (NOTCH, NOTCH_CAUSAL):
        if nonfinite_samples(x, rows=list(range(x.n_channels))) is not None:
            warn(f"{BLOCK_NAME}: some samples are not numbers (NaN / inf) — they stay as they are and the filter "
                 f"starts again after them")
        y = notch_bank(x.data, x.fs, freqs, p.q, zero_phase=p.method == NOTCH)
    else:
        window = int(round(p.window_s * x.fs))
        if window * p.freq / x.fs < 3:
            raise ValueError(f"Window {p.window_s:g} s is shorter than 3 cycles of {p.freq:g} Hz; use a longer window.")
        if window > x.n_samples:
            warn(f"Recording shorter than the window: fitted as one {x.duration:.3g} s window.")
        clean = good_mask(x)
        clean = None if clean.all() else clean
        y = np.asarray(x.data, np.float32) - fit_line_noise(x.data, x.fs, freqs, window, p.drift, clean)
    return x.derive(y.astype(np.float32, copy=False), {"op": BLOCK_NAME, **to_dict(p), "freqs": freqs})


