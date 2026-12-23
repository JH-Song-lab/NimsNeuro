"""Block: Coherence — how strongly two channels oscillate together, per frequency (Welch, Hann windows).

Magnitude-squared coherence is 0 (no consistent relation at that frequency) to 1 (one channel is a
fixed scaled / shifted copy of the other at that frequency); the same as scipy.signal.coherence.
The phase and the imaginary coherence (which ignores zero-lag mixing such as volume conduction or a
shared reference) come along at no extra cost. See nims/modlib/internal/spectral/coherence.py.

  * Pairs: every pair of the chosen channels, one reference channel with each of the others, or pairs
    ticked from a list.
  * Window length sets the frequency resolution (1 / window); shorter windows average more windows
    and bias coherence less (very few windows push it towards 1 — a warning says so).
  * Artifacts: bad channels are skipped; only windows inside clean segments are used.

Output: one table ("table"); `Table rows` chooses its rows:
  * per pair (default): one row per pair × band: pair ("A–B"), channel_a, channel_b, band, f_lo, f_hi,
    coherence (mean over the band), and imag_coherence (mean imaginary coherence) when ticked.
  * per frequency: one row per pair × frequency (the curves): pair, channel_a, channel_b, freq_hz,
    coherence, phase_rad, and imag_coherence when ticked.

Window (double-click): the block settings on the left; on the right the spectrum of one pair (pair box)
— coherence, phase or imaginary coherence ("Show"), optionally with the mean of all pairs and the chosen
bands shaded — redrawn whenever a setting changes. The block attaches the curves to its table for the
window (in memory only; nims/framework/core/block_plot.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from nims.api import signal_bytes
from nims.api import SignalData, TableData, attach_plot, param, processor, to_dict, warn
from nims.modlib.internal.connectivity.pairs import PairFields, pairs_text, resolve_pairs
from nims.modlib.internal.spectral.band_fields import BandFields, bands_text, chosen_bands
from nims.modlib.internal.spectral.coherence import coherence_measures, cross_spectra

BLOCK_NAME = "Coherence"
PER_PAIR, PER_FREQ = "per pair (band means)", "per frequency"
ROW_MODES = [PER_PAIR, PER_FREQ]


@dataclass
class CoherenceOptions:
    segment: float = param(1.0, label="Window length (s)", min=0.001, decimals=3,
                           help="Welch window; frequency resolution = 1 / window length")
    overlap: float = param(50.0, label="Window overlap (%)", min=0.0, max=95.0, decimals=1)
    rows: str = param(PER_PAIR, label="Table rows", choices=ROW_MODES,
                      help="per pair: mean coherence of each band; per frequency: the whole curves")
    imaginary: bool = param(False, label="Imaginary coherence in table",
                            help="Adds the (mean) imaginary coherence (ignores zero-lag mixing)")


@dataclass
class CoherenceParams(BandFields, CoherenceOptions, PairFields):   # pairs, options, then bands
    pass


@dataclass
class CoherenceView:
    """What the Coherence window draws (attached to the output table): one row per pair."""
    pairs: list                      # ["1–2", …]
    freqs: np.ndarray                # Hz
    coherence: np.ndarray            # (n_pairs, n_freqs) 0 … 1
    phase: np.ndarray                # (n_pairs, n_freqs) radians (negative: B lags A)
    imag: np.ndarray                 # (n_pairs, n_freqs) −1 … 1
    n_windows: int = 0
    bands: list = field(default_factory=list)   # [(name, lo, hi)] of the table


def describe(p: CoherenceParams) -> list[tuple[str, str]]:
    return [("pairs", pairs_text(p)), ("bands", bands_text(p) if p.rows == PER_PAIR else "rows per frequency")]


def band_means(freqs: np.ndarray, values: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Mean of each row over the frequencies in [lo, hi] (NaN when none falls inside)."""
    idx = (freqs >= lo) & (freqs <= hi)
    if not idx.any():
        return np.full(len(values), np.nan)
    return values[:, idx].mean(axis=1)


def _band_rows(labels, ids, freqs, msc, imag, bands) -> dict:
    cols = {k: [] for k in ("pair", "channel_a", "channel_b", "band", "f_lo", "f_hi", "coherence",
                            "imag_coherence")}
    means = [(band_means(freqs, msc, lo, hi), band_means(freqs, imag, lo, hi)) for _, lo, hi in bands]
    empty = [b[0] for b, (mean_c, _) in zip(bands, means) if np.isnan(mean_c).all()]
    for k, label in enumerate(labels):
        for (name, lo, hi), (mean_c, mean_i) in zip(bands, means):
            cols["pair"].append(label)
            cols["channel_a"].append(ids[k][0])
            cols["channel_b"].append(ids[k][1])
            cols["band"].append(name)
            cols["f_lo"].append(lo)
            cols["f_hi"].append(hi)
            cols["coherence"].append(float(mean_c[k]))
            cols["imag_coherence"].append(float(mean_i[k]))
    if empty:
        step = freqs[1] - freqs[0] if len(freqs) > 1 else 0
        warn(f"{BLOCK_NAME}: no frequencies in {', '.join(empty)} (above {freqs[-1]:g} Hz or narrower than "
             f"the frequency step {step:g} Hz; use a longer window)")
    return cols


def _freq_rows(labels, ids, freqs, msc, phase, imag) -> dict:
    n, nf = len(labels), len(freqs)
    return {"pair": np.repeat(labels, nf).tolist(),
            "channel_a": [a for a, _ in ids for _ in range(nf)],
            "channel_b": [b for _, b in ids for _ in range(nf)],
            "freq_hz": np.tile(freqs, n), "coherence": msc.ravel().astype(float),
            "phase_rad": phase.ravel().astype(float), "imag_coherence": imag.ravel().astype(float)}


def memory(p: CoherenceParams, inputs) -> int:
    """Bytes needed: the channels' short-time spectra (complex), and for every pair its cross spectrum and the
    window's cross terms (complex, one value per frequency of the window)."""
    x = inputs.get("in")
    try:
        _rows, pairs, _ = resolve_pairs(x, p, BLOCK_NAME)
        n_pairs = len(pairs)
    except Exception:
        n_pairs = x.n_channels * (x.n_channels - 1) // 2
    freqs = int(round(p.segment * x.fs)) // 2 + 1
    return 18 * signal_bytes(x) + 64 * n_pairs * freqs


@processor(BLOCK_NAME, inputs={"in": SignalData}, outputs={"table": TableData},
           params=CoherenceParams, window=BLOCK_NAME, describe=describe, memory=memory)
def coherence(p: CoherenceParams, **inputs) -> TableData:
    """Coherence between channel pairs per frequency, as a table of the mean per band (or of every frequency).
    Double-click to choose the pairs and the bands and to see the spectra."""
    x: SignalData = inputs["in"]
    if x.n_channels == 0 or x.n_samples == 0:
        raise ValueError("The input has no data")
    per_pair = p.rows != PER_FREQ
    bands = chosen_bands(p) if per_pair else chosen_bands(p, check=False)
    rows, pairs, labels = resolve_pairs(x, p, BLOCK_NAME)
    freqs, auto, cross, n_win = cross_spectra(x, rows, pairs, p.segment, p.overlap)
    msc, phase, imag = coherence_measures(auto, cross, pairs)
    ids = [[x.channels[rows[a]], x.channels[rows[b]]] for a, b in pairs]
    options = {k: v for k, v in to_dict(p).items() if k not in BandFields.__dataclass_fields__}
    step = {"op": BLOCK_NAME, "windows": n_win, "pairs": len(pairs), "bands": [list(b) for b in bands], **options}
    if per_pair:
        cols = _band_rows(labels, ids, freqs, msc, imag, bands)
    else:
        cols = _freq_rows(labels, ids, freqs, msc, phase, imag)
    if not p.imaginary:
        del cols["imag_coherence"]
    table = TableData.from_columns(cols, ids=[c for c in ("pair", "band", "freq_hz") if c in cols],
                                   info=["channel_a", "channel_b", "f_lo", "f_hi"],
                                   source=dict(x.source, name=BLOCK_NAME), history=list(x.history) + [step])
    view = CoherenceView(pairs=list(labels), freqs=freqs, coherence=msc.astype(np.float32),
                         phase=phase.astype(np.float32), imag=imag.astype(np.float32), n_windows=n_win,
                         bands=[tuple(b) for b in bands])
    return attach_plot(table, view)
