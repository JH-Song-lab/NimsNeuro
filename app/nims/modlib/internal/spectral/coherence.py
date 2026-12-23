"""Analysis: coherence between channel pairs (Welch cross-spectra), used by the Coherence block.

For two channels A and B, with Saa, Sbb their power spectra and Sab = mean(conj(FFT A) · FFT B) their
cross-spectrum (averaged over Hann windows, 50 % overlap by default, the mean removed in each window):

    coherence (magnitude-squared)  |Sab|² / (Saa · Sbb)        0 … 1, same as scipy.signal.coherence
    phase                          angle(Sab), radians         negative when B lags A
    imaginary coherence            Im(Sab) / √(Saa · Sbb)      −1 … 1, blind to zero-lag mixing
                                                               (volume conduction, a common reference)

Each channel is transformed once per window, so many pairs cost little more than one. Windows are
processed in chunks, so memory stays small on long recordings.

Annotation aware like the PSD (nims/modlib/internal/spectral/psd.py): windows only come from clean segments
(outside bad intervals); every window of every segment is averaged with the same weight.
Coherence from few windows is biased upward (1 window gives exactly 1): a warning says so.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

from nims.api import SignalData, good_segments, progress, warn

CHUNK_BYTES = 64_000_000   # work memory per chunk of windows
MIN_WINDOWS = 6            # fewer windows: coherence is strongly biased upward


def window_plan(x: SignalData, segment_s: float, what: str = "Coherence",
                rows=None) -> tuple[int, list[tuple[int, int]]]:
    """(nperseg, clean segments at least one window long). Shortens the window to the longest clean
    segment when needed (with a warning), as the PSD does."""
    if x.n_samples == 0:
        raise ValueError("No samples")
    nperseg = max(2, min(int(round(x.fs * segment_s)), x.n_samples))
    segs = good_segments(x, rows=rows)
    if not segs:
        raise ValueError("The whole recording is marked bad")
    longest = max(b - a for a, b in segs)
    if longest < nperseg:
        warn(f"{what}: longest clean segment is {longest / x.fs:.3g} s — window length reduced to it")
        nperseg = max(2, longest)
    used = [(a, b) for a, b in segs if b - a >= nperseg]
    if len(used) < len(segs):
        warn(f"{what}: {len(segs) - len(used)} clean segment(s) shorter than the window were skipped")
    return nperseg, used


def cross_spectra(x: SignalData, rows: list[int], pairs: list[tuple[int, int]], segment_s: float,
                  overlap: float = 50.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Averaged spectra of data rows `rows` and cross-spectra of `pairs` (indices into `rows`).

    Returns (freqs, auto[len(rows), n_freqs] real, cross[len(pairs), n_freqs] complex, n_windows).
    Unscaled (the scale cancels in every coherence measure)."""
    nperseg, used = window_plan(x, segment_s, rows=rows)
    noverlap = min(nperseg - 1, max(0, int(nperseg * float(overlap) / 100.0)))
    step = nperseg - noverlap
    win = signal.get_window("hann", nperseg)
    freqs = np.fft.rfftfreq(nperseg, 1.0 / x.fs)
    nf = len(freqs)
    auto = np.zeros((len(rows), nf))
    cross = np.zeros((len(pairs), nf), complex)
    ia = np.array([a for a, _ in pairs], int)
    ib = np.array([b for _, b in pairs], int)
    per_chunk = max(1, int(CHUNK_BYTES // max(1, len(rows) * nperseg * 24)))
    n_windows = 0
    total = sum((b - a - nperseg) // step + 1 for a, b in used)
    for a, b in used:
        starts = a + step * np.arange((b - a - nperseg) // step + 1)
        for k in range(0, len(starts), per_chunk):
            progress(n_windows, total)                                       # and Stop stops here
            s = starts[k:k + per_chunk]
            block = np.asarray(x.data[rows, int(s[0]):int(s[-1]) + nperseg], np.float64)
            frames = np.lib.stride_tricks.sliding_window_view(block, nperseg, axis=-1)[:, ::step]
            frames = (frames - frames.mean(axis=-1, keepdims=True)) * win     # detrend 'constant'
            spec = np.fft.rfft(frames, axis=-1)                                # (rows, windows, freqs)
            auto += (spec.real ** 2 + spec.imag ** 2).sum(axis=1)
            for p in range(len(pairs)):
                cross[p] += (np.conj(spec[ia[p]]) * spec[ib[p]]).sum(axis=0)
            n_windows += len(s)
    if n_windows < MIN_WINDOWS:
        warn(f"Coherence: only {n_windows} window(s) averaged — values are biased towards 1; "
             f"use a shorter window or a longer recording")
    return freqs, auto / n_windows, cross / n_windows, n_windows


def coherence_measures(auto: np.ndarray, cross: np.ndarray, pairs: list[tuple[int, int]]
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(magnitude-squared coherence, phase in rad, imaginary coherence), each (n_pairs, n_freqs)."""
    ia = [a for a, _ in pairs]
    ib = [b for _, b in pairs]
    denom = auto[ia] * auto[ib]
    with np.errstate(divide="ignore", invalid="ignore"):
        msc = np.where(denom > 0, (cross.real ** 2 + cross.imag ** 2) / denom, 0.0)
        imag = np.where(denom > 0, cross.imag / np.sqrt(denom), 0.0)
    return np.clip(msc, 0.0, 1.0), np.angle(cross), imag
