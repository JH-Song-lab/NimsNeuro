"""IIR filtering of a long signal piece by piece, with exactly the result of scipy's sosfilt / sosfiltfilt on the
whole signal (bit for bit). Used by the Frequency filter block on a signal still in its file (LazyArray).

An IIR filter's output at a sample depends on everything before it (and, filtered forwards and backwards, on
everything after it too), so pieces cannot simply overlap. Instead the filter's state is kept:

  fit(x, sos, zero_phase)   goes over the signal once forwards, keeping the filter's state at every STEP-th sample
                            (of the signal as sosfiltfilt extends it at both ends); for zero phase it then goes
                            over it once backwards (recomputing each step's forward output from its kept state) and
                            keeps the backward filter's state at the same places. Only states are kept: per place
                            sections × channels × 2 numbers.
  part(x, rows, a, b, ...)  samples a..b of the filtered signal: each step they touch is filtered forwards from its
                            kept state (and backwards from the kept backward state at its end).

Each step is computed with the very operations sosfilt does on the whole signal (the same float64 values, the same
order: sosfilt continues from a given state exactly as from its own), and the ends are extended as sosfiltfilt
extends them (odd extension, 3 × the number of taps), so the result is identical.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

from nims.api import check_cancel, progress

STEP = 1 << 16          # samples between kept states
READ_BYTES = 64 * 1024 ** 2   # one read of the input while fitting


def edge_of(sos: np.ndarray) -> int:
    """sosfiltfilt's extension at each end (padtype "odd", padlen None)."""
    n_sections = sos.shape[0]
    ntaps = 2 * n_sections + 1
    ntaps -= min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum()))
    return ntaps * 3


def _ext(x, rows, e0: int, e1: int, edge: int) -> np.ndarray:
    """Samples e0..e1 of the signal extended by `edge` at each end, as scipy's odd_ext makes it (float32)."""
    n = x.shape[1]
    parts = []
    if e0 < edge:                                     # left: 2·x[0] − x[edge − j]
        j = np.arange(e0, min(e1, edge))
        first = x.read(rows, 0, 1)
        src = x.read(rows, int(edge - j[-1]), int(edge - j[0]) + 1)[:, ::-1]
        parts.append(2 * first - src)
    m0, m1 = max(e0, edge), min(e1, edge + n)
    if m1 > m0:
        parts.append(x.read(rows, m0 - edge, m1 - edge))
    if e1 > edge + n:                                 # right: 2·x[n−1] − x[n − 2 − k]
        k = np.arange(max(e0, edge + n) - edge - n, e1 - edge - n)
        last = x.read(rows, n - 1, n)
        src = x.read(rows, int(n - 2 - k[-1]), int(n - 2 - k[0]) + 1)[:, ::-1]
        parts.append(2 * last - src)
    return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)


def _zi(sos: np.ndarray) -> np.ndarray:
    return signal.sosfilt_zi(sos).reshape(sos.shape[0], 1, 2)


def fit(x, sos: np.ndarray, zero_phase: bool) -> dict:
    """Go over the signal (x: LazyArray (channels, samples)) and keep the filter states (module docstring).
    Returns the parameters of part()."""
    sos = np.asarray(sos, np.float64)
    n_ch, n = x.shape
    edge = edge_of(sos) if zero_phase else 0
    if zero_phase and n <= edge:
        raise ValueError(f"The length of the input vector x must be greater than padlen, which is {edge}.")
    n_ext = n + 2 * edge
    n_steps = -(-n_ext // STEP)
    group = max(1, READ_BYTES // max(1, n_ch * 4 * STEP))          # steps per read
    fwd = np.empty((n_steps, sos.shape[0], n_ch, 2))
    state = _zi(sos) * _ext(x, None, 0, 1, edge) if zero_phase else np.zeros((sos.shape[0], n_ch, 2))
    y_last = None
    total = 2 * n_steps if zero_phase else n_steps
    for g0 in range(0, n_steps, group):
        g1 = min(n_steps, g0 + group)
        block = _ext(x, None, g0 * STEP, min(n_ext, g1 * STEP), edge)
        for c in range(g0, g1):
            check_cancel()
            fwd[c] = state
            piece = block[:, (c - g0) * STEP:(c - g0 + 1) * STEP]
            y, state = signal.sosfilt(sos, piece, axis=-1, zi=state)
            y_last = y[:, -1:]
        progress(g1, total)
    params = {"sos": sos, "zero_phase": bool(zero_phase), "edge": edge, "n": n, "fwd": fwd, "bwd": None}
    if not zero_phase:
        return params
    bwd = np.empty((n_steps + 1, sos.shape[0], n_ch, 2))
    state = _zi(sos) * y_last
    bwd[n_steps] = state
    for g1 in range(n_steps, 0, -group):
        g0 = max(0, g1 - group)
        block = _ext(x, None, g0 * STEP, min(n_ext, g1 * STEP), edge)
        for c in range(g1 - 1, g0 - 1, -1):
            check_cancel()
            piece = block[:, (c - g0) * STEP:(c - g0 + 1) * STEP]
            y, _ = signal.sosfilt(sos, piece, axis=-1, zi=fwd[c])
            _, state = signal.sosfilt(sos, y[:, ::-1], axis=-1, zi=state)
            bwd[c] = state
        progress(n_steps + (n_steps - g0), total)
    params["bwd"] = bwd
    return params


def part(x, rows, a: int, b: int, sos, zero_phase, edge, n, fwd, bwd) -> np.ndarray:
    """Samples a..b of the filtered signal (rows: None = all), float32 — ComputedArray's compute function."""
    sel = slice(None) if rows is None else np.asarray(rows, np.int64)
    n_ext = n + 2 * edge
    e_a, e_b = a + edge, b + edge
    out = []
    for c in range(e_a // STEP, -(-e_b // STEP)):
        e0, e1 = c * STEP, min(n_ext, (c + 1) * STEP)
        y, _ = signal.sosfilt(sos, _ext(x, rows, e0, e1, edge), axis=-1, zi=fwd[c][:, sel, :])
        if zero_phase:
            y, _ = signal.sosfilt(sos, y[:, ::-1], axis=-1, zi=bwd[c + 1][:, sel, :])
            y = y[:, ::-1]
        out.append(y[:, max(e0, e_a) - e0:min(e1, e_b) - e0])
    y = out[0] if len(out) == 1 else np.concatenate(out, axis=1)
    return y.astype(np.float32, copy=False)


def state_bytes(n_ch: int, n: int, sos_sections: int, zero_phase: bool) -> int:
    """Memory the kept states take."""
    steps = -(-(n + 2 * 3 * (2 * sos_sections + 1)) // STEP) + 1
    return steps * sos_sections * n_ch * 2 * 8 * (2 if zero_phase else 1)
