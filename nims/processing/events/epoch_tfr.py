"""Block: Epoch time-frequency — event-related spectral perturbation (ERSP) and inter-trial
coherence (ITC) of epochs, with Morlet wavelets.

Each epoch of each channel is convolved with complex Morlet wavelets (`cycles` cycles at every
frequency, from `min` to `max` Hz, `count` frequencies spaced evenly on a log or linear scale).
  * ERSP: power |w * x|² averaged over epochs (µV² for a µV signal; a sine of amplitude A gives A²),
          then compared with the baseline = the mean power of each frequency before the onset
          (`Baseline length` s before the onset, 0 = every sample before it):
            none            the power itself
            percent change  (power − baseline) / baseline × 100
            dB              10 · log10(power / baseline)
  * ITC:  |mean over epochs of the phase|: 0 = random phase across trials, 1 = perfectly phase-locked.
`Time step` keeps one time point every … ms (0 = every sample) to keep the result small.
Wavelets longer than the epoch make the edges (mostly the low frequencies) unreliable: a warning
says so; use longer epochs (Epochs block Before / After) or fewer cycles.
The output is shown by the "Epoch time-frequency" scope (ERSP / ITC image, channel picker).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import fftconvolve

from nims.core.params import param, to_dict
from nims.core.registry import processor
from nims.core.warnings import warn
from nims.data import EpochedData
from nims.data.epoch_tfr import EpochTfrData
from nims.processing._pickers import labels_pick

from .epochs import parse_labels

BLOCK_NAME = "Epoch time-frequency"
SPACINGS = ["log", "linear"]
BASELINES = ["none", "percent change", "dB"]
WAVELET_SD = 3.0  # wavelet support: ± this many standard deviations of its Gaussian
MAX_BYTES = 2 * 1024 ** 3


@dataclass
class EpochTfrParams:
    fmin: float = param(4.0, label="Min frequency (Hz)", min=0.0, decimals=3)
    fmax: float = param(40.0, label="Max frequency (Hz)", min=0.0, decimals=3)
    n_freqs: int = param(20, label="Frequencies", min=1, max=500, help="Number of frequencies")
    spacing: str = param("log", label="Spacing", choices=SPACINGS)
    cycles: float = param(3.0, label="Cycles", min=1.0, decimals=2,
                          help="Wavelet cycles: more = finer frequency, coarser time resolution")
    baseline: str = param("percent change", label="Baseline", choices=BASELINES)
    baseline_len: float = param(0.0, label="Baseline length (s)", min=0.0, decimals=4,
                                help="Seconds before the onset used as baseline (0 = everything before it)",
                                show=lambda p: p.baseline != "none")
    labels: str = param("", label="Event labels", help="Only epochs with these labels (nothing chosen = all)",
                        pick=labels_pick("in"))
    step_ms: float = param(5.0, label="Time step (ms)", min=0.0, decimals=3,
                           help="Keep one time point every … ms (0 = every sample)")


def frequencies(p: EpochTfrParams, fs: float) -> np.ndarray:
    lo, hi, n = float(p.fmin), float(p.fmax), int(p.n_freqs)
    if lo <= 0 or hi < lo:
        raise ValueError("Epoch time-frequency: need 0 < min frequency ≤ max frequency.")
    if hi >= fs / 2:
        raise ValueError(f"Epoch time-frequency: the max frequency must be below half the sampling rate "
                         f"({fs / 2:g} Hz).")
    if n < 1:
        raise ValueError("Epoch time-frequency: at least one frequency is needed.")
    if n == 1 or hi == lo:
        return np.array([lo])
    return np.geomspace(lo, hi, n) if p.spacing == "log" else np.linspace(lo, hi, n)


def morlet(f: float, fs: float, cycles: float) -> np.ndarray:
    """Complex Morlet wavelet, scaled so that a sine of amplitude A gives |w * x| = A."""
    sd = cycles / (2 * np.pi * f)
    half = int(np.ceil(WAVELET_SD * sd * fs))
    t = np.arange(-half, half + 1) / fs
    gauss = np.exp(-t ** 2 / (2 * sd ** 2))
    return np.exp(2j * np.pi * f * t) * gauss / (gauss.sum() / 2)


def tfr(x: np.ndarray, fs: float, freqs: np.ndarray, cycles: float) -> tuple[np.ndarray, np.ndarray]:
    """x (n_epochs, n_samples) -> (power, itc), each (n_freqs, n_samples)."""
    x = np.asarray(x, np.float64)
    x = x - x.mean(axis=1, keepdims=True)
    power = np.empty((len(freqs), x.shape[1]))
    itc = np.empty_like(power)
    for i, f in enumerate(freqs):
        c = fftconvolve(x, morlet(f, fs, cycles)[None, :], mode="same", axes=1)
        mag = np.abs(c)
        power[i] = (mag ** 2).mean(axis=0)
        itc[i] = np.abs((c / np.where(mag > 0, mag, 1.0)).mean(axis=0))
    return power, itc


def apply_baseline(power: np.ndarray, t: np.ndarray, mode: str, length: float) -> np.ndarray:
    """power (..., n_freqs, n_times); baseline over the pre-onset times."""
    if mode == "none":
        return power
    pre = t < 0
    if length > 0:
        pre &= t >= -length - 1e-12
    if not pre.any():
        raise ValueError("Epoch time-frequency: the baseline needs time before the onset. Cut the epochs "
                         "with Before > 0 (Epochs block), or set Baseline to none.")
    base = power[..., pre].mean(axis=-1, keepdims=True)
    base = np.where(base > 0, base, np.finfo(float).tiny)
    if mode == "dB":
        return 10 * np.log10(np.maximum(power, np.finfo(float).tiny) / base)
    return (power - base) / base * 100.0


@processor(BLOCK_NAME, inputs={"in": EpochedData}, outputs={"out": EpochTfrData},
           params=EpochTfrParams, category="Events", window="Settings form")
def epoch_tfr(p: EpochTfrParams, **inputs) -> EpochTfrData:
    """ERSP (power change from the pre-onset baseline) and inter-trial coherence with Morlet wavelets."""
    x: EpochedData = inputs["in"]
    wanted = set(parse_labels(p.labels))
    rows = [i for i in range(x.n_epochs) if not wanted or (i < len(x.epoch_labels) and x.epoch_labels[i] in wanted)]
    if not rows:
        raise ValueError(f'Epoch time-frequency: no epochs with labels "{p.labels}". '
                         f"Labels: {', '.join(sorted(set(x.epoch_labels))) or '-'}")
    if p.baseline not in BASELINES:
        raise ValueError(f"Epoch time-frequency: unknown baseline {p.baseline!r} (use {', '.join(BASELINES)}).")
    fs = float(x.fs)
    freqs = frequencies(p, fs)
    t = x.epoch_time()
    if p.baseline != "none":
        apply_baseline(np.ones((1, len(t))), t, p.baseline, float(p.baseline_len))  # checks the pre-onset part
    step = max(1, int(round(float(p.step_ms) / 1000.0 * fs))) if p.step_ms > 0 else 1
    keep = np.arange(0, len(t), step)
    size = 2 * x.n_channels * len(freqs) * len(keep) * 4
    if size > MAX_BYTES:
        raise ValueError(f"Epoch time-frequency: the result would need {size / 1e9:.1f} GB; use fewer "
                         f"frequencies, a larger time step or fewer channels.")
    longest = 2 * WAVELET_SD * p.cycles / (2 * np.pi * freqs.min())
    if longest > x.epoch_length:
        warn(f"Epoch time-frequency: the {freqs.min():g} Hz wavelet ({longest:.2f} s) is longer than the "
             f"epoch ({x.epoch_length:g} s); the edges are unreliable (use longer epochs or fewer cycles)")
    ersp = np.empty((x.n_channels, len(freqs), len(keep)), np.float32)
    itc = np.empty_like(ersp)
    for c in range(x.n_channels):
        power, phase = tfr(x.data[rows, c, :], fs, freqs, p.cycles)
        ersp[c] = apply_baseline(power, t, p.baseline, float(p.baseline_len))[:, keep]
        itc[c] = phase[:, keep]
    info = {"op": BLOCK_NAME, "epochs": len(rows), **to_dict(p)}
    return EpochTfrData(freqs=freqs, times=t[keep], ersp=ersp, itc=itc, baseline=p.baseline, n_epochs=len(rows),
                        **dict(x.inherit(), history=list(x.history) + [info]))
