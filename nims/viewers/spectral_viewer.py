"""Viewer block: Spectral analysis — legacy "Frequency analysis" tab as a live block.

Inputs  "in"   the signal to analyse (legacy "Filtered data")
        "raw?" optional second signal (legacy "Raw data"); when connected the window offers the
               legacy Raw / Filtered choice separately for the PSD and the spectrogram.
Outputs "psd"          SpectrumData of every good channel (or their mean when averaging)
        "spectrogram"  SpectrogramData of every good channel ("Spectrogram channels": all / the shown channel /
                       chosen ones). Within SG_BUDGET_MB in all: past it, frames are averaged in time
                       (with a warning) — choose fewer channels for full time resolution.
        "bands"        TableData: band power of every channel of "psd" (or of the mean), one row per
                       channel × band — channel, (name), band, f_lo, f_hi, power, power_db, relative.
                       Save it or feed it to the statistics blocks.

The window (nims/gui/viewers/spectral_viewer_window.py) shows the PSD in dB, the band power bars of
the shown channel and the spectrogram image; its controls edit these params, which recomputes the
block live. Both computations respect artifact annotations (bad channels skipped, bad intervals
left out of the PSD, spectrogram frames over bad intervals blank); the band table is made from the
PSD, so the same holds for it.

Band power (the window's "Band power" box; hidden on the block face):
  * bands: Delta 0.5–4, Theta 4–8, Alpha 8–13, Beta 13–30, Gamma 30–80, High Gamma 80–150 Hz, each
    with a tick box and editable edges, plus two custom bands (nims/analysis/spectral/band_fields.py);
  * absolute power (signal units², optionally also in dB) and / or relative power (band / total;
    total = the chosen bands added up, the whole spectrum or a range of your own;
    nims/analysis/spectral/band_table.py);
  * `band_integration`: Trapezoid (default) or Simpson (legacy), see band_power.py. It decides both
    the bars and the table (a result setting; older workspaces stored it as display-only, same name).
The bars show the same bands and rule as the table, so window and table agree. Band settings that
cannot be used (no band ticked, 'to' not above 'from') give a warning and leave those rows out; the
PSD and spectrogram keep working while a band is being edited.

Spectrogram method ("Spectrogram method"; STFT is the default and the legacy behaviour):
  STFT            scipy.signal.spectrogram with `window` points and `overlap` %.
  Morlet wavelet  complex Morlet wavelets from `wl_fmin` to `wl_fmax` Hz (`wl_n_freqs` frequencies,
                  log or linear spacing), `wl_cycles` cycles (fixed, or increasing linearly up to
                  `wl_cycles_max` at the highest frequency); power averaged in `wl_step_ms` bins.
  Multitaper      DPSS tapers on the same sliding windows as STFT; `mt_nw` time-bandwidth and
                  `mt_tapers` tapers (0 = automatic, 2·NW − 1).
Only the parameters of the chosen method are shown (param show=).

Display-only params (frequency range, colour map) and the selected channel do not recompute the
PSD: results are memoised per input object, so only a changed input or PSD setting redoes Welch
(the band table is memoised per PSD and band settings).
"""
from __future__ import annotations

import dataclasses
import threading
import warnings
import weakref
from dataclasses import dataclass

import numpy as np

from nims.core.params import Pick, param, split_list
from nims.core.registry import RENAMED, processor
from nims.core.warnings import warn
from nims.data import SignalData, SpectrogramData, SpectrumData, TableData
from nims.analysis.spectral.band_fields import BandFields
from nims.analysis.spectral.band_power import INTEGRATION_HELP, INTEGRATIONS, TRAPEZOID
from nims.analysis.spectral.band_table import BandTableOptions, band_columns, options_dict, usable_bands
from nims.analysis.spectral.psd import compute_psd
from nims.analysis.spectral.tfr_methods import METHODS, MULTITAPER, STFT, WAVELET, signal_tfr
from nims.analysis.spectral.wavelet import CYCLE_MODES, SPACINGS, cycles_per_frequency, frequency_grid
from nims.processing._pickers import channel_options

BLOCK_NAME = "Spectral analysis"
RENAMED["Spectral Viewer"] = BLOCK_NAME    # its name until 2026-11
FILTERED, RAW = "Filtered data", "Raw data"      # legacy comboBox_psd_dataType items
SOURCES = [FILTERED, RAW]
COLORMAPS = ["viridis", "plasma", "inferno", "magma", "turbo", "CET-L17"]
SG_ALL, SG_SHOWN, SG_CHOSEN = "All channels", "Shown channel", "Chosen channels"
SG_CHANNELS = [SG_ALL, SG_SHOWN, SG_CHOSEN]
SG_BUDGET_MB = 512            # the whole spectrogram output (all its channels)


@dataclass
class SpectralViewerOptions:
    psd_source: str = param(FILTERED, label="PSD data", choices=SOURCES,
                            help="Filtered = the 'in' port, Raw = the 'raw' port (legacy Raw/Filtered choice)")
    segment: float = param(10.0, label="PSD segment length (s)", min=0.001, decimals=3,
                           help="Welch nperseg = fs × segment (legacy: 10 s)")
    average: bool = param(False, label="Average channels", help="Legacy 'averaging': mean PSD of all good channels")
    spec_source: str = param(FILTERED, label="Spectrogram data", choices=SOURCES)
    sg_channels: str = param(SG_ALL, label="Spectrogram channels", choices=SG_CHANNELS,
                             help="Channels in the 'spectrogram' output (the window shows the one picked under "
                                  "Display). All: every good channel; a long recording may get a coarser time step")
    sg_chosen: str = param("", label="Spectrogram of", help="Channels of the 'spectrogram' output",
                           pick=Pick("many", channel_options("in"), empty="all good", all_toggle=True),
                           show=lambda p: p.sg_channels == SG_CHOSEN)
    spec_method: str = param(STFT, label="Spectrogram method", choices=METHODS,
                             help="STFT = short-time Fourier (legacy); Morlet wavelet = wavelet convolution; "
                                  "Multitaper = sliding windows with DPSS tapers")
    window: int = param(256, label="Spectrogram window (pts)", min=8, max=1_000_000,
                        show=lambda p: p.spec_method != WAVELET)
    overlap: float = param(50.0, label="Spectrogram overlap (%)", min=0.0, max=99.0,
                           show=lambda p: p.spec_method != WAVELET)
    mt_nw: float = param(3.0, label="Time-bandwidth (NW)", min=0.5, max=100.0, decimals=1,
                         help="Multitaper smoothing: larger = less noise, wider frequency peaks (typical 2–4)",
                         show=lambda p: p.spec_method == MULTITAPER)
    mt_tapers: int = param(0, label="Tapers (0 = auto)", min=0, max=200,
                           help="Number of DPSS tapers; 0 = automatic (2·NW − 1)",
                           show=lambda p: p.spec_method == MULTITAPER)
    wl_fmin: float = param(2.0, label="Wavelet from (Hz)", min=0.01, decimals=2,
                           show=lambda p: p.spec_method == WAVELET)
    wl_fmax: float = param(200.0, label="Wavelet to (Hz)", min=0.01, decimals=2,
                           help="Kept below half the sampling rate",
                           show=lambda p: p.spec_method == WAVELET)
    wl_n_freqs: int = param(40, label="Wavelet frequencies", min=1, max=500,
                            show=lambda p: p.spec_method == WAVELET)
    wl_spacing: str = param("log", label="Frequency spacing", choices=SPACINGS,
                            show=lambda p: p.spec_method == WAVELET)
    wl_cycles_mode: str = param("fixed", label="Cycles", choices=CYCLE_MODES,
                                help="fixed = same cycles at every frequency; increasing = more cycles at "
                                     "higher frequencies",
                                show=lambda p: p.spec_method == WAVELET)
    wl_cycles: float = param(7.0, label="Cycles (lowest freq.)", min=1.0, max=100.0, decimals=1,
                             help="More cycles = finer frequency, coarser time resolution",
                             show=lambda p: p.spec_method == WAVELET)
    wl_cycles_max: float = param(15.0, label="Cycles (highest freq.)", min=1.0, max=200.0, decimals=1,
                                 show=lambda p: p.spec_method == WAVELET and p.wl_cycles_mode == "increasing")
    wl_step_ms: float = param(10.0, label="Wavelet time step (ms)", min=0.01, decimals=2,
                              help="Power is averaged over bins of this length (keeps long recordings small)",
                              show=lambda p: p.spec_method == WAVELET)
    channel: str = param("", label="Channel", help="Channel id shown (empty = first good channel)")
    f_min: float = param(0.0, label="Min frequency (Hz)", min=0.0, decimals=1, view=True)
    f_max: float = param(2000.0, label="Max frequency (Hz)", min=0.0, decimals=1, help="Legacy freqRange [0, 2000]",
                         view=True)
    colormap: str = param("viridis", label="Colour map", choices=COLORMAPS, view=True)
    band_integration: str = param(TRAPEZOID, label="Band power rule", choices=INTEGRATIONS, hidden=True,
                                  help=INTEGRATION_HELP)


@dataclass
class SpectralViewerParams(BandTableOptions, BandFields, SpectralViewerOptions):
    """Viewer settings, then the bands, then the band table's power options (reversed base order)."""


# --- memo: recompute only when the input object or a relevant setting changes ------------------
class _Memo:
    """Small identity-keyed memo: (input object, key) -> value, holding the input weakly."""

    def __init__(self, size: int = 6):
        self.size = size
        self._items: list[tuple[weakref.ref, tuple, object]] = []
        self._lock = threading.Lock()

    def get(self, obj, key: tuple, make):
        with self._lock:
            self._items = [it for it in self._items if it[0]() is not None]
            for ref, k, value in self._items:
                if ref() is obj and k == key:
                    return value
        value = make()
        with self._lock:
            self._items.append((weakref.ref(obj), key, value))
            del self._items[:-self.size]
        return value


_memo = _Memo()


def pick_source(choice: str, x_in: SignalData, raw: SignalData | None, what: str) -> SignalData:
    if choice == RAW:
        if raw is not None:
            return raw
        warn(f"{what}: 'Raw data' selected but the 'raw' port is not connected — using 'in'")
    return x_in


def channel_row(x: SignalData, channel: str) -> int:
    """Row of the channel whose id reads `channel`; default = first good channel (else row 0)."""
    text = str(channel).strip()
    if text:
        for i, c in enumerate(x.channels):
            if str(c) == text:
                return i
        warn(f"Channel {text} is not in the data — showing the first channel")
    bad = set(x.bad_channels)
    return next((i for i, c in enumerate(x.channels) if c not in bad), 0)


def spectral_psd(x: SignalData, p: SpectralViewerParams) -> SpectrumData:
    return _memo.get(x, ("psd", float(p.segment), bool(p.average)),
                     lambda: compute_psd(x, p.segment, "all", p.average,
                                         {"op": "PSD", "segment": p.segment, "average": p.average}))


def wavelet_settings(x: SignalData, p: SpectralViewerParams) -> tuple:
    """(frequencies, cycles per frequency) of the wavelet method; the top is kept below Nyquist."""
    lo, hi = float(p.wl_fmin), float(p.wl_fmax)
    if hi >= x.fs / 2:
        top = 0.49 * x.fs
        warn(f"Wavelet: {hi:g} Hz is not below half the sampling rate, using up to {top:g} Hz")
        hi = top
    if lo <= 0 or lo > hi:
        raise ValueError(f"Wavelet: need 0 < 'from' <= 'to' frequency (got {lo:g} to {hi:g} Hz).")
    freqs = frequency_grid(lo, hi, p.wl_n_freqs, p.wl_spacing)
    return freqs, cycles_per_frequency(freqs, p.wl_cycles, p.wl_cycles_mode, p.wl_cycles_max)


def spectrogram_key(p: SpectralViewerParams) -> tuple:
    """Settings the spectrogram depends on (memo key)."""
    if p.spec_method == WAVELET:
        return (WAVELET, float(p.wl_fmin), float(p.wl_fmax), int(p.wl_n_freqs), p.wl_spacing, p.wl_cycles_mode,
                float(p.wl_cycles), float(p.wl_cycles_max) if p.wl_cycles_mode == "increasing" else None,
                float(p.wl_step_ms))
    if p.spec_method == MULTITAPER:
        return (MULTITAPER, int(p.window), float(p.overlap), float(p.mt_nw), int(p.mt_tapers))
    return (STFT, int(p.window), float(p.overlap))


def spectrogram_rows(x: SignalData, p: SpectralViewerParams) -> list[int]:
    """Rows of the spectrogram output: every good channel, the shown one, or the chosen ones."""
    if p.sg_channels == SG_SHOWN:
        return [channel_row(x, p.channel)]
    bad = {str(c) for c in x.bad_channels}
    rows = [i for i, c in enumerate(x.channels) if str(c) not in bad] or [channel_row(x, p.channel)]
    if p.sg_channels == SG_CHOSEN and split_list(p.sg_chosen):
        wanted = set(split_list(p.sg_chosen))
        rows = [i for i, c in enumerate(x.channels) if str(c) in wanted] or rows
    return rows


def thin_frames(d: SpectrogramData, max_frames: int) -> SpectrogramData:
    """At most `max_frames` time frames: groups of k frames averaged (NaN frames — bad intervals — ignored)."""
    nt = len(d.times)
    if nt <= max_frames or max_frames < 1:
        return d
    k = int(np.ceil(nt / max_frames))
    m = nt // k * k
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)              # all-NaN groups (bad intervals) stay NaN
        sx = np.nanmean(d.sxx[..., :m].reshape(d.sxx.shape[0], d.sxx.shape[1], m // k, k), axis=-1)
        t = d.times[:m].reshape(-1, k).mean(axis=1)
        if m < nt:
            sx = np.concatenate([sx, np.nanmean(d.sxx[..., m:], axis=-1, keepdims=True)], axis=-1)
            t = np.append(t, d.times[m:].mean())
    return dataclasses.replace(d, sxx=sx.astype(np.float32), times=t)


def spectral_spectrogram(x: SignalData, p: SpectralViewerParams) -> SpectrogramData:
    rows = spectrogram_rows(x, p)
    return _memo.get(x, ("spectrogram", tuple(rows)) + spectrogram_key(p), lambda: _spectrogram_of(x, p, rows))


def _spectrogram_of(x: SignalData, p: SpectralViewerParams, rows: list[int]) -> SpectrogramData:
    """One channel at a time (peak memory of one channel), thinned in time to stay within SG_BUDGET_MB."""
    parts, thinned = [], 1
    for row in rows:
        d = _one_spectrogram(x, p, row)
        frame_bytes = max(1, d.sxx.shape[1]) * 4 * len(rows)
        max_frames = int(SG_BUDGET_MB * 1e6 // frame_bytes)
        before = len(d.times)
        d = thin_frames(d, max_frames)
        thinned = max(thinned, int(np.ceil(before / max(len(d.times), 1))))
        parts.append(d)
    if thinned > 1:
        warn(f"{BLOCK_NAME}: the spectrogram of {len(rows)} channel(s) would need more than {SG_BUDGET_MB} MB — "
             f"frames averaged {thinned}× in time. Choose fewer channels (Spectrogram channels) for full resolution.")
    first = parts[0]
    if len(parts) == 1:
        return first
    names = [x.channel_names[r] for r in rows] if x.channel_names else []
    step = dict(first.history[-1], channels=", ".join(str(x.channels[r]) for r in rows))
    return dataclasses.replace(first, sxx=np.concatenate([d.sxx for d in parts], axis=0),
                               channels=[x.channels[r] for r in rows], channel_names=names,
                               history=list(first.history[:-1]) + [step])


def _one_spectrogram(x: SignalData, p: SpectralViewerParams, row: int) -> SpectrogramData:
    method = p.spec_method if p.spec_method in METHODS else STFT
    step = {"op": "Spectrogram", "window": p.window, "overlap": p.overlap, "channels": str(x.channels[row])}
    kw = dict(window=p.window, overlap=p.overlap)
    if method == WAVELET:
        freqs, cycles = wavelet_settings(x, p)
        step = {"op": "Spectrogram", "method": method, "from": float(freqs[0]), "to": float(freqs[-1]),
                "frequencies": len(freqs), "spacing": p.wl_spacing, "cycles": p.wl_cycles,
                "cycles mode": p.wl_cycles_mode, "time step (ms)": p.wl_step_ms, "channels": str(x.channels[row])}
        if p.wl_cycles_mode == "increasing":
            step["cycles max"] = p.wl_cycles_max
        kw = dict(freqs=freqs, cycles=cycles, step_s=float(p.wl_step_ms) / 1000.0)
    elif method == MULTITAPER:
        step = dict(step, method=method, nw=p.mt_nw, tapers=p.mt_tapers)
        kw.update(nw=p.mt_nw, tapers=p.mt_tapers)
    return signal_tfr(x, [row], method, step=step, **kw)


def integration_of(p) -> str:
    """The band power rule (an unknown name from an edited file falls back to Trapezoid)."""
    return p.band_integration if p.band_integration in INTEGRATIONS else TRAPEZOID


def band_key(p: SpectralViewerParams) -> tuple:
    """Settings the band table depends on (memo key)."""
    return (tuple(getattr(p, f) for f in BandFields.__dataclass_fields__) + tuple(options_dict(p).values())
            + (integration_of(p),))


def spectral_bands(s: SpectrumData, p: SpectralViewerParams) -> TableData:
    """Band power table of every row of the PSD (bad channels are already left out of it)."""
    def make():
        bands = usable_bands(p, BLOCK_NAME)
        names = list(s.channel_names) if s.channel_names else []
        cols = band_columns(p, s.freqs, s.psd, list(s.channels), names, bands, integration_of(p), BLOCK_NAME)
        step = {"op": "Band power", "bands": [list(b) for b in bands], "integration": integration_of(p),
                **options_dict(p)}
        return TableData.from_columns(cols, source=dict(s.source, name=f"{BLOCK_NAME} bands"),
                                      history=list(s.history) + [step])
    return _memo.get(s, ("bands",) + band_key(p), make)


@processor(BLOCK_NAME, inputs={"in": SignalData, "raw?": SignalData},
           outputs={"psd": SpectrumData, "spectrogram": SpectrogramData, "bands": TableData},
           params=SpectralViewerParams, category="Spectral", window=BLOCK_NAME)
def spectral_viewer(p: SpectralViewerParams, **inputs) -> dict:
    """Live PSD + band power + spectrogram (legacy Frequency analysis tab), plus a band power table
    of every channel ('bands'). Optional 'raw' input enables the legacy Raw / Filtered data choice."""
    x_in, raw = inputs["in"], inputs.get("raw")
    if x_in.n_channels == 0 or x_in.n_samples == 0:
        raise ValueError("The input has no data")
    psd = spectral_psd(pick_source(p.psd_source, x_in, raw, "PSD"), p)
    return {"psd": psd, "bands": spectral_bands(psd, p),
            "spectrogram": spectral_spectrogram(pick_source(p.spec_source, x_in, raw, "Spectrogram"), p)}
