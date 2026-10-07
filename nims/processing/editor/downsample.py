"""Block: Downsample a continuous recording (anti-aliased by default).

Modes
  * Factor: keep 1 of every `factor` samples (fs_out = fs / factor).
  * Target rate: fs_out = target_fs. A non-integer ratio fs / target_fs is realised with a
    rational up/down pair (fractions.Fraction.limit_denominator) and resample_poly; a warning
    is shown when the achieved rate differs from the requested one.

Methods
  * Polyphase (resample_poly): FIR anti-alias filter, any rational ratio.
  * Decimate (IIR, zero phase): scipy.signal.decimate (Chebyshev I, filtfilt); integer factors
    only, factors above 13 are split into several stages.
  * Pick every Nth (no anti-alias): plain slicing, keeps the original sample values.

t0 is preserved (the first output sample is at the first input sample time) and artifact
annotations are unchanged: bad_intervals are absolute seconds, so they stay valid.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy import signal

from nims.core.params import param, to_dict
from nims.core.registry import processor
from nims.core.warnings import warn
from nims.data import SignalData

POLYPHASE = "Polyphase (resample_poly)"
DECIMATE = "Decimate (IIR, zero phase)"
PICK = "Pick every Nth (no anti-alias)"
MAX_DENOMINATOR = 4096   # largest up/down used for a rational (Target rate) ratio
MAX_STAGE = 13           # scipy recommends decimate() factors <= 13 per call


@dataclass
class DownsampleParams:
    mode: str = param("Factor", label="Mode", choices=["Factor", "Target rate"])
    factor: int = param(10, label="Factor", min=1, help="Mode Factor: fs_out = fs / factor",
                        show=lambda p: p.mode == "Factor")
    target_fs: float = param(1000.0, label="Target rate (Hz)", min=0.001, decimals=3,
                             help="Mode Target rate: output sampling rate", show=lambda p: p.mode == "Target rate")
    method: str = param(POLYPHASE, label="Method", choices=[POLYPHASE, DECIMATE, PICK],
                        help="Polyphase / Decimate low-pass filter before downsampling (anti-alias)")


def rational_ratio(fs: float, target_fs: float) -> tuple[int, int]:
    """(up, down) with up/down ~= target_fs/fs, both at most MAX_DENOMINATOR."""
    r = (Fraction(target_fs) / Fraction(fs)).limit_denominator(MAX_DENOMINATOR)
    if r.numerator == 0:
        raise ValueError(f"Target rate {target_fs:g} Hz is too low for fs = {fs:g} Hz.")
    return r.numerator, r.denominator


def decimation_stages(q: int) -> list[int]:
    """Split an integer factor into stages <= MAX_STAGE (prime factors > 13 stay whole)."""
    primes, n, d = [], q, 2
    while d * d <= n:
        while n % d == 0:
            primes.append(d)
            n //= d
        d += 1
    if n > 1:
        primes.append(n)
    stages: list[int] = []
    for f in sorted(primes, reverse=True):     # first-fit decreasing packing
        for i, s in enumerate(stages):
            if s * f <= MAX_STAGE:
                stages[i] = s * f
                break
        else:
            stages.append(f)
    return sorted(stages, reverse=True)


def _per_channel(data: np.ndarray, fn) -> np.ndarray:
    """Apply fn to each row (keeps peak memory at one channel of float64 work arrays)."""
    rows = [np.asarray(fn(np.asarray(data[i], np.float64)), np.float32) for i in range(data.shape[0])]
    return np.stack(rows) if rows else np.zeros((0, 0), np.float32)


@processor("Downsample", inputs={"in": SignalData}, outputs={"out": SignalData},
           params=DownsampleParams, category="Data Editor")
def downsample(p: DownsampleParams, **inputs) -> SignalData:
    """Reduce the sampling rate (by a factor or to a target rate), with anti-alias filtering by default."""
    x: SignalData = inputs["in"]
    if not x.fs or x.fs <= 0:
        raise ValueError("Input has no valid sampling rate.")
    if p.mode == "Target rate":
        if p.target_fs <= 0:
            raise ValueError("Target rate must be positive.")
        if p.target_fs > x.fs * (1 + 1e-12):
            raise ValueError(f"Target rate {p.target_fs:g} Hz is above the input rate {x.fs:g} Hz "
                             "(this block only downsamples).")
        up, down = rational_ratio(x.fs, p.target_fs)
        requested = float(p.target_fs)
    else:
        if int(p.factor) < 1:
            raise ValueError("Factor must be at least 1.")
        up, down = 1, int(p.factor)
        requested = x.fs / down

    method = p.method
    if up != 1 and method != POLYPHASE:
        warn(f"fs {x.fs:g} Hz -> {requested:g} Hz is not an integer factor: using polyphase resampling "
             f"(up {up} / down {down}) instead of '{method}'.")
        method = POLYPHASE
    fs_out = x.fs * up / down
    if abs(fs_out - requested) > 1e-9 * requested:
        warn(f"Requested {requested:g} Hz, achieved {fs_out:.6g} Hz (ratio {up}/{down}).")

    data = x.data
    if up == down:
        warn("Ratio is 1: data passed through unchanged.")
        y = np.asarray(data, np.float32)
    elif x.n_samples == 0:
        y = np.zeros((x.n_channels, 0), np.float32)
    elif method == PICK:
        y = np.ascontiguousarray(data[:, ::down], dtype=np.float32)
    elif method == DECIMATE:
        stages = decimation_stages(down)
        if max(stages) > MAX_STAGE:
            warn(f"Decimation stage factor {max(stages)} > {MAX_STAGE} (prime): the IIR filter may be "
                 "inaccurate; consider Polyphase.")
        min_len = 27  # decimate's filtfilt needs > 3 * (order 8 + 1) samples per stage

        def fn(row):
            for q in stages:
                if row.shape[-1] <= min_len:
                    raise ValueError(f"Signal too short ({row.shape[-1]} samples) for IIR decimation; "
                                     "use Polyphase.")
                row = signal.decimate(row, q, ftype="iir", zero_phase=True)
            return row
        y = _per_channel(data, fn)
    else:
        y = _per_channel(data, lambda row: signal.resample_poly(row, up, down))

    step = {"op": "Downsample", **to_dict(p), "method_used": method, "up": up, "down": down,
            "fs_in": x.fs, "fs_out": fs_out}
    return x.derive(y, step, fs=fs_out)
