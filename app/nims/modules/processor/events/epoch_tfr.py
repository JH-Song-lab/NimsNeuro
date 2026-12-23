"""Block: Epoch time-frequency — event-related spectral perturbation (ERSP) and inter-trial
coherence (ITC) of epochs, with Morlet wavelets (default), STFT or multitaper.

Method (only the settings of the chosen method are shown):
  Morlet wavelet  each epoch of each channel is convolved with complex Morlet wavelets, from `min`
                  to `max` Hz, `count` frequencies spaced evenly on a log or linear scale. Cycles are
                  the same at every frequency ("fixed") or rise linearly from `cycles` at the lowest
                  to `cycles (highest)` at the highest frequency ("increasing").
  STFT            a Hann window of `Window` ms centred on each time point (Fourier frequencies
                  every 1 / window Hz between min and max).
  Multitaper      the same sliding window with several DPSS tapers averaged (`Time-bandwidth NW`,
                  `Tapers`, 0 = automatic 2·NW − 1): less noisy power, wider frequency peaks.
  With STFT / multitaper, time points whose window does not fit inside the epoch are NaN (blank).

  * ERSP: power averaged over epochs (µV² for a µV signal; a sine of amplitude A gives A² with every
          method), then compared with the baseline = the mean power of each frequency before the onset
          (`Baseline length` s before the onset, 0 = every sample before it):
            none            the power itself
            percent change  (power − baseline) / baseline × 100
            dB              10 · log10(power / baseline)
  * ITC:  |mean over epochs of the phase|: 0 = random phase across trials, 1 = perfectly phase-locked
          (multitaper: computed per taper, then averaged over the tapers weighted by their power).
`Time step` keeps one time point every … ms (0 = every sample) to keep the result small.
Wavelets longer than the epoch make the edges (mostly the low frequencies) unreliable: a warning
says so; use longer epochs (Epochs block Before / After) or fewer cycles.
The algorithms are in nims/modlib/internal/spectral/ (wavelet.py, sliding_fft.py, multitaper.py).
The output is shown by the "Time-frequency view" (ERSP / ITC image, channel picker).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal.windows import hann

from nims.api import EpochTfrData, EpochedData, labels_pick, param, processor, progress, split_list, to_dict, warn
from nims.modlib.internal.spectral.multitaper import dpss_tapers
from nims.modlib.internal.spectral.sliding_fft import epoch_tapered_tfr
from nims.modlib.internal.spectral.tfr_methods import METHODS, MULTITAPER, STFT, WAVELET
from nims.modlib.internal.spectral.wavelet import (CYCLE_MODES, SPACINGS, WAVELET_SD, cycles_per_frequency,  # noqa: F401
                                                   epoch_wavelet_tfr, frequency_grid, morlet, wavelet_length)

BLOCK_NAME = "Epoch time-frequency"
BASELINES = ["none", "percent change", "dB"]
MAX_BYTES = 2 * 1024 ** 3


def _wavelet(p) -> bool:
    return p.method == WAVELET


@dataclass
class EpochTfrParams:
    method: str = param(WAVELET, label="Method", choices=METHODS,
                        help="Morlet wavelet (default), STFT = sliding Hann window, Multitaper = sliding "
                             "window with DPSS tapers")
    fmin: float = param(4.0, label="Min frequency (Hz)", min=0.0, decimals=3)
    fmax: float = param(40.0, label="Max frequency (Hz)", min=0.0, decimals=3)
    n_freqs: int = param(20, label="Frequencies", min=1, max=500, help="Number of frequencies", show=_wavelet)
    spacing: str = param("log", label="Spacing", choices=SPACINGS, show=_wavelet)
    cycles_mode: str = param("fixed", label="Cycles mode", choices=CYCLE_MODES,
                             help="fixed = same cycles at every frequency; increasing = more cycles at higher "
                                  "frequencies", show=_wavelet)
    cycles: float = param(3.0, label="Cycles", min=1.0, decimals=2,
                          help="Wavelet cycles (at the lowest frequency when increasing): more = finer "
                               "frequency, coarser time resolution", show=_wavelet)
    cycles_max: float = param(10.0, label="Cycles (highest freq.)", min=1.0, decimals=2,
                              show=lambda p: p.method == WAVELET and p.cycles_mode == "increasing")
    window_ms: float = param(200.0, label="Window (ms)", min=1.0, decimals=2,
                             help="Sliding window length: longer = finer frequency (1 / window Hz), "
                                  "coarser time resolution", show=lambda p: p.method != WAVELET)
    nw: float = param(2.0, label="Time-bandwidth (NW)", min=0.5, max=100.0, decimals=1,
                      help="Multitaper smoothing: larger = less noise, wider frequency peaks",
                      show=lambda p: p.method == MULTITAPER)
    tapers: int = param(0, label="Tapers (0 = auto)", min=0, max=200,
                        help="Number of DPSS tapers; 0 = automatic (2·NW − 1)",
                        show=lambda p: p.method == MULTITAPER)
    baseline: str = param("percent change", label="Baseline", choices=BASELINES)
    baseline_len: float = param(0.0, label="Baseline length (s)", min=0.0, decimals=4,
                                help="Seconds before the onset used as baseline (0 = everything before it)",
                                show=lambda p: p.baseline != "none")
    labels: str = param("", label="Event labels", help="Only epochs with these labels (nothing chosen = all)",
                        pick=labels_pick("in"))
    step_ms: float = param(5.0, label="Time step (ms)", min=0.0, decimals=3,
                           help="Keep one time point every … ms (0 = every sample)")


def check_range(p: EpochTfrParams, fs: float):
    lo, hi = float(p.fmin), float(p.fmax)
    if lo <= 0 or hi < lo:
        raise ValueError("Epoch time-frequency: need 0 < min frequency ≤ max frequency.")
    if hi >= fs / 2:
        raise ValueError(f"Epoch time-frequency: the max frequency must be below half the sampling rate "
                         f"({fs / 2:g} Hz).")


def frequencies(p: EpochTfrParams, fs: float) -> np.ndarray:
    """Wavelet frequencies."""
    check_range(p, fs)
    if int(p.n_freqs) < 1:
        raise ValueError("Epoch time-frequency: at least one frequency is needed.")
    return frequency_grid(p.fmin, p.fmax, p.n_freqs, p.spacing)


def tfr(x: np.ndarray, fs: float, freqs: np.ndarray, cycles) -> tuple[np.ndarray, np.ndarray]:
    """x (n_epochs, n_samples) -> (power, itc), each (n_freqs, n_samples) (Morlet wavelets)."""
    return epoch_wavelet_tfr(x, fs, freqs, cycles)


def window_tapers(p: EpochTfrParams, fs: float, epoch_samples: int) -> np.ndarray:
    """(K, W) tapers of the STFT (one Hann window) or multitaper method."""
    w = int(round(float(p.window_ms) / 1000.0 * fs))
    if w < 4:
        raise ValueError("Epoch time-frequency: the window must be at least 4 samples long.")
    if w > epoch_samples:
        raise ValueError(f"Epoch time-frequency: the window ({w / fs:g} s) is longer than the epoch "
                         f"({epoch_samples / fs:g} s); use a shorter window or longer epochs.")
    if p.method == MULTITAPER:
        return dpss_tapers(w, p.nw, p.tapers)
    return hann(w, sym=False)[None, :]


def apply_baseline(power: np.ndarray, t: np.ndarray, mode: str, length: float) -> np.ndarray:
    """power (..., n_freqs, n_times); baseline over the pre-onset times (NaN time points ignored)."""
    if mode == "none":
        return power
    pre = t < 0
    if length > 0:
        pre &= t >= -length - 1e-12
    if not pre.any():
        raise ValueError("Epoch time-frequency: the baseline needs time before the onset. Cut the epochs "
                         "with Before > 0 (Epochs block), or set Baseline to none.")
    part = power[..., pre]
    if np.isnan(part).any():
        if np.isnan(part).all(axis=-1).any():
            raise ValueError("Epoch time-frequency: no baseline time point has a whole window inside the "
                             "epoch. Use a shorter window, a longer baseline or longer epochs.")
        base = np.nanmean(part, axis=-1, keepdims=True)
    else:
        base = part.mean(axis=-1, keepdims=True)
    base = np.where(base > 0, base, np.finfo(float).tiny)
    if mode == "dB":
        with np.errstate(invalid="ignore"):
            return 10 * np.log10(np.maximum(power, np.finfo(float).tiny) / base)
    return (power - base) / base * 100.0


def _ersp_units(x, baseline: str) -> dict:
    """The ERSP's unit: the signal's unit² (power), or "%" / "dB" after a baseline."""
    if baseline == "percent change":
        return dict(unit="%", channel_units={})
    if baseline == "dB":
        return dict(unit="dB", channel_units={})
    return x.power_units(per_hz=False)


@processor(BLOCK_NAME, inputs={"in": EpochedData}, outputs={"out": EpochTfrData},
           params=EpochTfrParams, window="Settings form")
def epoch_tfr(p: EpochTfrParams, **inputs) -> EpochTfrData:
    """ERSP (power change from the pre-onset baseline) and inter-trial coherence with Morlet wavelets,
    STFT or multitaper."""
    x: EpochedData = inputs["in"]
    wanted = set(split_list(p.labels))
    rows = [i for i in range(x.n_epochs) if not wanted or (i < len(x.epoch_labels) and x.epoch_labels[i] in wanted)]
    if not rows:
        raise ValueError(f'Epoch time-frequency: no epochs with labels "{p.labels}". '
                         f"Labels: {', '.join(sorted(set(x.epoch_labels))) or '-'}")
    if p.baseline not in BASELINES:
        raise ValueError(f"Epoch time-frequency: unknown baseline {p.baseline!r} (use {', '.join(BASELINES)}).")
    if p.method not in METHODS:
        raise ValueError(f"Epoch time-frequency: unknown method {p.method!r} (use {', '.join(METHODS)}).")
    fs = float(x.fs)
    t = x.epoch_time()
    if p.method == WAVELET:
        freqs = frequencies(p, fs)
        cycles = cycles_per_frequency(freqs, p.cycles, p.cycles_mode, p.cycles_max)
    else:
        check_range(p, fs)
        tapers = window_tapers(p, fs, len(t))
        all_f = np.fft.rfftfreq(tapers.shape[1], 1.0 / fs)
        freq_idx = np.flatnonzero((all_f >= float(p.fmin) - 1e-9) & (all_f <= float(p.fmax) + 1e-9))
        if not len(freq_idx):
            raise ValueError(f"Epoch time-frequency: a {p.window_ms:g} ms window has frequencies every "
                             f"{all_f[1]:g} Hz, none between {p.fmin:g} and {p.fmax:g} Hz. Use a longer window "
                             f"or a wider frequency range.")
        freqs = all_f[freq_idx]
    if p.baseline != "none":
        apply_baseline(np.ones((1, len(t))), t, p.baseline, float(p.baseline_len))  # checks the pre-onset part
    step = max(1, int(round(float(p.step_ms) / 1000.0 * fs))) if p.step_ms > 0 else 1
    keep = np.arange(0, len(t), step)
    size = 2 * x.n_channels * len(freqs) * len(keep) * 4
    if size > MAX_BYTES:
        raise ValueError(f"Epoch time-frequency: the result would need {size / 1e9:.1f} GB; use fewer "
                         f"frequencies, a larger time step or fewer channels.")
    if p.method == WAVELET:
        i = int(np.argmax([wavelet_length(f, c) for f, c in zip(freqs, cycles)]))
        longest = wavelet_length(freqs[i], cycles[i])
        if longest > x.epoch_length:
            warn(f"Epoch time-frequency: the {freqs[i]:g} Hz wavelet ({longest:.2f} s) is longer than the "
                 f"epoch ({x.epoch_length:g} s); the edges are unreliable (use longer epochs or fewer cycles)")
    ersp = np.empty((x.n_channels, len(freqs), len(keep)), np.float32)
    itc = np.empty_like(ersp)
    left_out = 0
    for c in range(x.n_channels):
        progress(c, x.n_channels, "channels")
        d = np.asarray(x.data[rows, c, :])
        finite = np.isfinite(d).all(axis=1)   # an epoch with a sample that is not a number would make the average NaN
        if not finite.all():
            left_out += int((~finite).sum())
            d = d[finite]
        if not len(d):
            ersp[c], itc[c] = np.nan, np.nan
            continue
        if p.method == WAVELET:
            power, phase = tfr(d, fs, freqs, cycles)  # every sample: baseline as before
            ersp[c] = apply_baseline(power, t, p.baseline, float(p.baseline_len))[:, keep]
            phase = phase[:, keep]
        else:
            power, phase = epoch_tapered_tfr(d, fs, tapers, keep, freq_idx)
            ersp[c] = apply_baseline(power, t[keep], p.baseline, float(p.baseline_len))
        itc[c] = phase
    if left_out:
        warn(f"Epoch time-frequency: {left_out} epoch(s) of a channel with samples that are not numbers (NaN / inf) "
             f"were left out of its average")
    info = {"op": BLOCK_NAME, "epochs": len(rows), **to_dict(p)}
    return EpochTfrData(freqs=freqs, times=t[keep], ersp=ersp, itc=itc, baseline=p.baseline, n_epochs=len(rows),
                        method=p.method, **dict(x.inherit(), history=list(x.history) + [info],
                                                **_ersp_units(x, p.baseline)))
