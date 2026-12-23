"""Block: Downsample a continuous recording (anti-aliased by default).

Modes
  * Factor: keep 1 of every `factor` samples (fs_out = fs / factor).
  * Target rate: fs_out = target_fs. A non-integer ratio fs / target_fs is realised with a
    rational up/down pair (fractions.Fraction.limit_denominator) and resample_poly; a warning
    is shown when the achieved rate differs from the requested one.

Methods
  * Polyphase (resample_poly): FIR anti-alias filter, any rational ratio. The signal is continued past both
    ends by odd reflection first, so an offset or a trend does not droop at the ends (like Resample).
  * Decimate (IIR, zero phase): scipy.signal.decimate (Chebyshev I, filtfilt); integer factors
    only, factors above 13 are split into several stages.
  * Pick every Nth (no anti-alias): plain slicing, keeps the original sample values.

t0 is preserved (the first output sample is at the first input sample time) and artifact
annotations are unchanged: bad_intervals are absolute seconds, so they stay valid.

A recording still in its file (FileArray, large recordings) is read in time pieces that follow the file's own
blocks, so only the (smaller) result is held: Pick reads every Nth sample, Polyphase resamples each piece with
enough samples on both sides for the filter (pieces start on a multiple of `down`), which gives exactly the
result of resampling the whole signal at once. Decimate (IIR, zero phase) is not split: its filter runs over the
whole signal, so the recording is read whole first (when it fits in memory; else the block stops and says so).
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy import signal

from nims.api import LazyArray, SignalData, param, processor, progress, to_dict, warn
from nims.modlib.internal.common import per_channel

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


def ratio(p: DownsampleParams, fs: float) -> tuple[int, int, str, float]:
    """(up, down, method used, requested rate). Raises ValueError."""
    if not fs or fs <= 0:
        raise ValueError("Input has no valid sampling rate.")
    if p.mode == "Target rate":
        if p.target_fs <= 0:
            raise ValueError("Target rate must be positive.")
        if p.target_fs > fs * (1 + 1e-12):
            raise ValueError(f"Target rate {p.target_fs:g} Hz is above the input rate {fs:g} Hz "
                             "(this block only downsamples).")
        up, down = rational_ratio(fs, p.target_fs)
        requested = float(p.target_fs)
    else:
        if int(p.factor) < 1:
            raise ValueError("Factor must be at least 1.")
        up, down = 1, int(p.factor)
        requested = fs / down
    return up, down, (p.method if up == 1 else POLYPHASE), requested


def output(p: DownsampleParams, inputs) -> tuple[int, int, float]:
    """(bytes, channels, rate) of the result."""
    x = inputs.get("in")
    up, down, _, _ = ratio(p, x.fs)
    return x.n_channels * (-(-x.n_samples * up // down)) * 4, x.n_channels, x.fs * up / down


def memory(p: DownsampleParams, inputs) -> int:
    """Bytes needed: the result (twice while its rows are stacked) and one row's float64 work (more for Decimate's
    IIR filter), plus the whole recording for Decimate on a recording still in its file, else one piece of it."""
    x = inputs.get("in")
    try:
        up, down, method, _ = ratio(p, x.fs)
    except Exception:
        return 0
    out = x.n_channels * (-(-x.n_samples * up // down)) * 4
    row = (40 if method == DECIMATE else 20) * x.n_samples
    if not isinstance(x.data, LazyArray):
        return 2 * out + row
    if method == DECIMATE or up == down:
        return x.data.nbytes + 2 * out + row
    a, b = x.data.blocks()[0] if x.n_samples else (0, 0)
    return 2 * out + 3 * x.n_channels * (b - a) * 8   # a piece read and worked on in float64


def _reach(up: int, down: int) -> int:
    """Input samples resample_poly's filter reaches on each side."""
    return 10 * max(up, down) // up + 2


def _pad(up: int, down: int) -> int:
    """Samples added at each end (a multiple of `down`, so the output grid stays the same)."""
    return -(-_reach(up, down) // down) * down


def _polyphase(row: np.ndarray, up: int, down: int) -> np.ndarray:
    """resample_poly with the signal continued past both ends by odd reflection (the end level and slope go on, as
    filtfilt does), so an offset or a trend does not droop toward zero at the ends."""
    P = _pad(up, down)
    y = signal.resample_poly(np.pad(row, P, mode="reflect", reflect_type="odd"), up, down)
    first = P * up // down
    return y[first:first + -(-len(row) * up // down)]


def _polyphase_pieces(data: LazyArray, up: int, down: int) -> np.ndarray:
    """_polyphase of a recording still in its file, piece by piece (module docstring): equal to doing it whole.
    The pieces are cut from the padded signal (the padding made from the first / last samples)."""
    n_ch, n = data.shape
    n_out = -(-n * up // down)
    P, margin = _pad(up, down), _reach(up, down)
    if n <= P + 1:                                  # too short to cut: the whole is small
        return per_channel(data.read(None, 0, n), lambda row: _polyphase(row, up, down))
    head = np.pad(np.asarray(data.read(None, 0, P + 1), np.float64), ((0, 0), (P, 0)), mode="reflect",
                  reflect_type="odd")[:, :P]
    tail = np.pad(np.asarray(data.read(None, n - P - 1, n), np.float64), ((0, 0), (0, P)), mode="reflect",
                  reflect_type="odd")[:, -P:]
    N, shift = n + 2 * P, P * up // down             # padded length; first output kept

    def padded(s, e):                                # samples s..e of the padded signal
        parts = []
        if s < P:
            parts.append(head[:, s:min(e, P)])
        if e > P and s < P + n:
            parts.append(np.asarray(data.read(None, max(s, P) - P, min(e, P + n) - P), np.float64))
        if e > P + n:
            parts.append(tail[:, max(s, P + n) - P - n:e - P - n])
        return np.concatenate(parts, axis=1)

    out = np.empty((n_ch, n_out), np.float32)
    pieces = data.blocks()
    for i, (a, b) in enumerate(pieces):
        ka, kb = -(-a * up // down), (-(-b * up // down) if b < n else n_out)
        s, e = max(0, (a + P - margin) // down * down), min(N, b + P + margin) if b < n else N
        off = s * up // down
        chunk = padded(s, e)
        out[:, ka:kb] = per_channel(chunk, lambda row: signal.resample_poly(row, up, down)
                                    [ka + shift - off:kb + shift - off])
        progress(i + 1, len(pieces))
    return out


@processor("Downsample", inputs={"in": SignalData}, outputs={"out": SignalData},
           params=DownsampleParams, lazy=True, memory=memory, output=output)
def downsample(p: DownsampleParams, **inputs) -> SignalData:
    """Reduce the sampling rate (by a factor or to a target rate), with anti-alias filtering by default."""
    x: SignalData = inputs["in"]
    up, down, method, requested = ratio(p, x.fs)
    if method != p.method:
        warn(f"fs {x.fs:g} Hz -> {requested:g} Hz is not an integer factor: using polyphase resampling "
             f"(up {up} / down {down}) instead of '{p.method}'.")
    fs_out = x.fs * up / down
    if abs(fs_out - requested) > 1e-9 * requested:
        warn(f"Requested {requested:g} Hz, achieved {fs_out:.6g} Hz (ratio {up}/{down}).")

    data = x.data
    in_file = isinstance(data, LazyArray)
    if in_file and (method == DECIMATE or up == down):
        data = np.asarray(data)   # Decimate filters the whole signal: read it whole (memory was checked)
        in_file = False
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

        def fn_runs(row):
            """A row with samples that are not numbers: each clean stretch decimated on its own (the IIR filter
            over one NaN would make the whole row NaN), placed on the output samples it covers; the rest NaN."""
            ok = np.isfinite(row)
            if ok.all():
                return fn(row)
            n_out = len(row)
            for q in stages:
                n_out = -(-n_out // q)
            out = np.full(n_out, np.nan)
            edges = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(np.int8), [0]])))
            for a, b in zip(edges[::2], edges[1::2]):
                k0 = -(-a // down)                     # first output sample inside the stretch (input k0 · down)
                m = b - k0 * down
                long_enough = True
                for q in stages:                       # every stage needs more than min_len samples
                    if m <= min_len:
                        long_enough = False
                        break
                    m = -(-m // q)
                if not long_enough:                    # too short to filter: stays NaN
                    continue
                res = fn(row[k0 * down:b])
                out[k0:k0 + len(res)] = res[:n_out - k0]
            return out
        y = per_channel(data, fn_runs)
    elif in_file:
        y = _polyphase_pieces(data, up, down)
    else:
        y = per_channel(data, lambda row: _polyphase(row, up, down))

    step = {"op": "Downsample", **to_dict(p), "method_used": method, "up": up, "down": down,
            "fs_in": x.fs, "fs_out": fs_out}
    return x.derive(y, step, fs=fs_out)
