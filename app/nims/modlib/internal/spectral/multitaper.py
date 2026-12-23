"""Analysis: multitaper time–frequency power with DPSS (Slepian) tapers.

Each sliding window is multiplied by several different tapers that are as concentrated as possible
in a frequency band of ± W Hz; the spectra of the tapers are averaged. Compared with a single window
(STFT) the power estimate is much less noisy, at the cost of a frequency peak about 2 W wide.

  time-bandwidth NW   W × window duration. Larger = smoother estimate, wider peaks (typical 2–4).
  tapers K            how many tapers are averaged; automatic = 2·NW − 1 (the well-concentrated ones).

The windowing / Fourier work is in nims/modlib/internal/spectral/sliding_fft.py; this file builds the
tapers and computes the power of a continuous recording (`multitaper_spectrogram`, used by the
Spectral analysis) — the Epoch time-frequency block uses `dpss_tapers` with sliding_fft directly.
"""
from __future__ import annotations

import numpy as np
from scipy.signal.windows import dpss

from nims.api import SignalData, SpectrogramData
from nims.modlib.internal.spectral.sliding_fft import tapered_spectrogram
from nims.modlib.internal.spectral.spectrogram import bad_frames


def n_tapers(nw: float, tapers: int = 0) -> int:
    """Number of tapers: `tapers` if > 0, else 2·NW − 1 (at least 1)."""
    return int(tapers) if int(tapers) > 0 else max(1, int(np.floor(2 * float(nw) - 1)))


def dpss_tapers(window: int, nw: float, tapers: int = 0) -> np.ndarray:
    """(K, window) DPSS tapers, each with unit energy."""
    window = int(window)
    nw = float(nw)
    if window < 2:
        raise ValueError("Multitaper: the window needs at least 2 samples.")
    if not 0 < nw < window / 2:
        raise ValueError(f"Multitaper: the time-bandwidth NW must be between 0 and half the window "
                         f"({window / 2:g}).")
    k = n_tapers(nw, tapers)
    if k > window:
        raise ValueError(f"Multitaper: {k} tapers do not fit in a {window}-sample window.")
    return np.atleast_2d(dpss(window, nw, Kmax=k))


def multitaper_rows(x: SignalData, rows: list[int], window: int, overlap: float, nw: float, tapers: int = 0):
    """(freqs, absolute times, psd float32 [len(rows), n_freqs, n_frames]); bad frames are NaN."""
    window = min(int(window), x.n_samples)
    noverlap = int(window * overlap * 0.01)
    step = max(1, window - noverlap)
    f, t, sxx = tapered_spectrogram(x.data[rows], x.fs, dpss_tapers(window, nw, tapers), step)
    mask = bad_frames(x, sxx.shape[-1], window, step, rows)
    if mask.any():
        sxx[..., mask] = np.nan
    return f, x.t0 + t, sxx


def multitaper_spectrogram(x: SignalData, rows: list[int], window: int, overlap: float, nw: float,
                           tapers: int, step: dict) -> SpectrogramData:
    f, t, sxx = multitaper_rows(x, rows, window, overlap, nw, tapers)
    names = [x.channel_names[r] for r in rows] if x.channel_names else []
    return SpectrogramData(freqs=f, times=t, sxx=sxx, method="Multitaper",
                           **dict(x.inherit(), channels=[x.channels[r] for r in rows], channel_names=names,
                                  history=list(x.history) + [step], **x.power_units()))
