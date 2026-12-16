"""Rule-based ICA component classes for electrode arrays without head positions (probes, mesh / depth
electrodes, e.g. rat STN), used by the ICA blocks (FastICA artifact removal, Extended Infomax ICA; private module: not a block).

ICLabel (_iclabel.py) only fits scalp EEG: it needs electrode positions on the head. These rules look
only at each component's time course (spectrum, rhythm, shape) and at how its weight is spread over
the channels, so they work for any channel layout and sampling rate (raw 30 kHz data included).

Measures (one per component, in the labels table)
  line_fraction      share of the power (1 Hz .. 1 kHz) within ±1 Hz of the line frequency and harmonics
  heart_periodicity  how rhythmic the component's sharp beats are at heart-beat intervals (HEART_BPM:
                     rat 240-540 beats/min): autocorrelation of its sharpness at the beat interval minus
                     at half of it (slow bursts score ~0), only counted for spiky (QRS-like) components
  kurtosis           excess kurtosis of the component (sharp beats / pops are high)
  hf_slope           slope of the log spectrum over 30-300 Hz (neural ~ -2, muscle / white noise ~ 0)
  spike_band_ratio   power density 500-3000 Hz / 30-300 Hz: spikes (units) are well above 1, muscle
                     (EMG) falls off above ~500 Hz and stays below it (needs a rate of at least 6 kHz)
  channel_share      largest share of the component's weight on one channel (1 = one channel only)
  spread             number of channels the weight is effectively spread over
  uniformity         1 = the same weight, same sign on every channel (shown only: on a small array,
                     volume-conducted LFP is as uniform as reference noise, so it decides nothing)

Class, first rule that applies:
  Line noise     line_fraction >= LINE_MIN
  Heart          heart_periodicity >= HEART_MIN
  Neural (unit)  channel_share >= CHANNEL_MIN with spikes: spike_band_ratio >= UNIT_BAND_MIN and
                 kurtosis >= UNIT_KURTOSIS_MIN
  Channel noise  channel_share >= CHANNEL_MIN
  Muscle         hf_slope >= MUSCLE_SLOPE_MIN, bursty (kurtosis >= MUSCLE_KURTOSIS_MIN), spread over
                 at least a quarter of the channels, little power above 500 Hz (spike_band_ratio
                 below MUSCLE_BAND_MAX)
  Other          flat, featureless noise: hf_slope >= OTHER_SLOPE_MIN and |kurtosis| < 1
  Neural         everything else (LFP, oscillations such as STN beta, units)

Channel noise can also be real signal seen by one contact, so the block removes only Line noise,
Heart and Muscle by default.
The thresholds were set on synthetic recordings; check the labels table on real data.
Stimulation artifacts (DBS) are not classified yet.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

CLASSES = ["Neural", "Line noise", "Heart", "Muscle", "Channel noise", "Other"]
DEFAULT_REMOVE = ["Line noise", "Heart", "Muscle"]
MEASURES = ["line_fraction", "heart_periodicity", "kurtosis", "hf_slope", "spike_band_ratio", "channel_share",
            "spread", "uniformity"]

LINE_MIN = 0.5
HEART_MIN = 0.4
HEART_KURTOSIS_MIN = 3.0
HEART_BPM = (240.0, 540.0)
CHANNEL_MIN = 0.6
UNIT_BAND_MIN = 2.0
UNIT_KURTOSIS_MIN = 5.0
MUSCLE_SLOPE_MIN = -0.8
MUSCLE_KURTOSIS_MIN = 1.0
MUSCLE_BAND_MAX = 0.5
OTHER_SLOPE_MIN = -0.5
MAX_SECONDS = 120.0   # long recordings: measured on (evenly spread) pieces adding up to this
HEART_FS = 500.0      # rate the heart rhythm is measured at


def _psd(s: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    nper = int(min(len(s), max(256, round(fs))))  # ~1 Hz resolution
    return signal.welch(s, fs=fs, nperseg=nper)


def line_fraction(f: np.ndarray, p: np.ndarray, line_freq: float) -> float:
    band = (f >= 1.0) & (f <= min(1000.0, f[-1]))
    total = p[band].sum()
    if total <= 0:
        return 0.0
    near = np.zeros_like(band)
    for k in range(1, 11):
        if k * line_freq > f[-1] - 1:
            break
        near |= np.abs(f - k * line_freq) <= 1.0
    return float(p[near & band].sum() / total)


def hf_slope(f: np.ndarray, p: np.ndarray) -> float:
    hi = min(300.0, 0.8 * f[-1])
    band = (f >= 30.0) & (f <= hi) & (p > 0)
    if hi <= 60.0 or band.sum() < 5:
        return float("nan")
    return float(np.polyfit(np.log10(f[band]), np.log10(p[band]), 1)[0])


def spike_band_ratio(f: np.ndarray, p: np.ndarray) -> float:
    if f[-1] < 3000.0:
        return float("nan")
    low, high = (f >= 30) & (f <= 300), (f >= 500) & (f <= 3000)
    base = p[low].mean()
    return float(p[high].mean() / base) if base > 0 else float("nan")


def _excess_kurtosis(s: np.ndarray) -> float:
    s = s - s.mean()
    v = np.mean(s ** 2)
    return float(np.mean(s ** 4) / v ** 2 - 3.0) if v > 0 else 0.0


def heart_periodicity(s: np.ndarray, fs: float) -> tuple[float, float]:
    """(peak autocorrelation at heart-beat lags of the sharpness, excess kurtosis), at ~HEART_FS."""
    q = max(1, int(fs // HEART_FS))
    y = signal.resample_poly(s, 1, q) if q > 1 else np.asarray(s, np.float64)
    fs_y = fs / q
    kurt = _excess_kurtosis(y)
    lo, hi = 60.0 / HEART_BPM[1], 60.0 / HEART_BPM[0]
    if len(y) < 4 * hi * fs_y:
        return 0.0, kurt
    sharp = np.abs(np.diff(y))
    w = max(1, int(0.02 * fs_y))
    sharp = np.convolve(sharp, np.ones(w) / w, mode="same")
    sharp -= sharp.mean()
    n = len(sharp)
    spec = np.fft.rfft(sharp, 2 * n)
    ac = np.fft.irfft(spec * np.conj(spec))[:n]
    if ac[0] <= 0:
        return 0.0, kurt
    ac /= ac[0]
    a, b = int(lo * fs_y), int(np.ceil(hi * fs_y)) + 1
    peak = a + int(np.argmax(ac[a:b]))
    return float(max(0.0, ac[peak] - ac[peak // 2])), kurt


def spatial(a: np.ndarray) -> tuple[float, float, float]:
    """(channel_share, spread, uniformity) of one mixing column."""
    a2 = a ** 2
    total = a2.sum()
    if total <= 0:
        return 0.0, 0.0, 0.0
    share = float(a2.max() / total)
    spread = float(total ** 2 / (a2 ** 2).sum())
    uniformity = float(abs(a.sum()) / (np.sqrt(len(a)) * np.sqrt(total)))
    return share, spread, uniformity


def _pieces(n: int, fs: float) -> np.ndarray:
    """Sample indices of evenly spread 10 s pieces adding up to MAX_SECONDS (all samples if shorter)."""
    keep = int(MAX_SECONDS * fs)
    if n <= keep:
        return np.arange(n)
    piece = int(10 * fs)
    starts = np.linspace(0, n - piece, keep // piece).astype(np.int64)
    return (starts[:, None] + np.arange(piece)[None, :]).ravel()


def measure(A: np.ndarray, S: np.ndarray, fs: float, line_freq: float) -> list[dict]:
    """The MEASURES of every component (A: channels x components, S: components x samples)."""
    idx = _pieces(S.shape[1], fs)
    out = []
    for j in range(S.shape[0]):
        s = np.asarray(S[j, idx], np.float64)
        f, p = _psd(s, fs)
        heart, kurt = heart_periodicity(s, fs)
        share, spread, uniform = spatial(np.asarray(A[:, j], np.float64))
        out.append({"line_fraction": line_fraction(f, p, line_freq),
                    "heart_periodicity": heart if kurt >= HEART_KURTOSIS_MIN else 0.0,
                    "kurtosis": kurt, "hf_slope": hf_slope(f, p), "spike_band_ratio": spike_band_ratio(f, p),
                    "channel_share": share, "spread": spread, "uniformity": uniform})
    return out


def label(m: dict, n_channels: int) -> str:
    if m["line_fraction"] >= LINE_MIN:
        return "Line noise"
    if m["heart_periodicity"] >= HEART_MIN:
        return "Heart"
    if m["channel_share"] >= CHANNEL_MIN:
        unit = m["spike_band_ratio"] >= UNIT_BAND_MIN and m["kurtosis"] >= UNIT_KURTOSIS_MIN
        return "Neural" if unit else "Channel noise"
    if (m["hf_slope"] >= MUSCLE_SLOPE_MIN and m["kurtosis"] >= MUSCLE_KURTOSIS_MIN
            and m["spread"] >= max(2.0, n_channels / 4)
            and not m["spike_band_ratio"] >= MUSCLE_BAND_MAX):  # NaN (rate too low to tell): allowed
        return "Muscle"
    if m["hf_slope"] >= OTHER_SLOPE_MIN and abs(m["kurtosis"]) < 1.0:
        return "Other"
    return "Neural"


def classify(A: np.ndarray, S: np.ndarray, fs: float, line_freq: float) -> tuple[list[str], list[dict]]:
    """Class and measures of every component."""
    measures = measure(A, S, fs, line_freq)
    return [label(m, A.shape[0]) for m in measures], measures
