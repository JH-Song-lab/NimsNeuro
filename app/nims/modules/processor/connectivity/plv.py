"""Block: Phase locking (PLV) — how steady the phase difference between two channels is in a frequency band.

Each channel is band-passed (zero-phase Butterworth) and its phase taken from the Hilbert transform
(nims/modlib/internal/spectral/band_phase.py). For each pair and band:
  * PLV (phase-locking value): |mean of e^(i·Δphase)| — 0 = the phase difference wanders, 1 = it never changes.
    Zero-lag mixing (volume conduction, a shared reference) also gives a high PLV.
  * PLI (phase lag index): |mean sign of the phase difference| — counts only whether one channel leads or lags,
    so zero-lag (and 180°) mixing gives 0.
  * wPLI (weighted PLI): like PLI, weighted by how far from zero lag each moment is (less sensitive to noise).
  * mean phase: the average phase difference (radians, positive = channel A leads).
Pairs and bands are chosen as in Coherence (every pair, one channel vs the others, or ticked pairs; the standard
bands and two of your own). Artifacts: bad channels are skipped; each clean stretch between bad intervals is
filtered on its own and the first and last 3 cycles of the band are left out (filter ringing).

Double-click the block: its settings next to the PLV of every two channels in one band (matrix; click a cell)
and the distribution of the phase difference of the chosen pair (a peaked histogram = locked).

Output: table, one row per pair × band: pair, channel_a, channel_b, band, f_lo, f_hi, plv, pli, wpli,
mean_phase_rad, samples.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from nims.api import SignalData, TableData, attach_plot, good_segments, processor, to_dict, warn
from nims.modlib.internal.connectivity.pairs import PairFields, pairs_text, resolve_pairs
from nims.modlib.internal.spectral.band_fields import BandFields, bands_text, chosen_bands
from nims.modlib.internal.spectral.band_phase import band_analytic, check_band, edge_samples

BLOCK_NAME = "Phase locking (PLV)"
PHASE_BINS = 36


@dataclass
class PlvParams(BandFields, PairFields):      # pairs, then bands
    pass


@dataclass
class PlvView:
    """What the window draws (attached to the output table)."""
    channels: list                                  # ids of the channels taking part (matrix order)
    pairs: list                                     # [(a, b) indices into channels]
    labels: list                                    # "A–B"
    bands: list                                     # [(name, lo, hi)]
    plv: np.ndarray                                 # (n_pairs, n_bands)
    pli: np.ndarray
    wpli: np.ndarray
    hist: np.ndarray                                # (n_pairs, n_bands, PHASE_BINS) share of samples
    edges: np.ndarray = field(default_factory=lambda: np.linspace(-np.pi, np.pi, PHASE_BINS + 1))


def describe(p: PlvParams) -> list[tuple[str, str]]:
    return [("pairs", pairs_text(p)), ("bands", bands_text(p))]


def _pairs(x, p, name) -> tuple[int, int]:
    """(rows, pairs) the block computes (all pairs of every channel when the choice cannot be resolved here)."""
    try:
        rows, pairs, _ = resolve_pairs(x, p, name)
        return len(set(rows)), len(pairs)
    except Exception:
        return x.n_channels, x.n_channels * (x.n_channels - 1) // 2


def memory(p: PlvParams, inputs) -> int:
    """Bytes needed per sample of the longest clean stretch (one band at a time): each channel's analytic signal
    and each pair's cross product, its magnitude, unit vectors and phase."""
    x = inputs.get("in")
    rows, pairs = _pairs(x, p, BLOCK_NAME)
    return x.n_samples * (20 * rows + 115 * pairs)


@processor(BLOCK_NAME, inputs={"in": SignalData}, outputs={"table": TableData}, params=PlvParams,
           window=BLOCK_NAME, describe=describe, memory=memory)
def plv(p: PlvParams, **inputs) -> TableData:
    """Phase-locking value, phase lag index and weighted PLI between channel pairs, per frequency band."""
    x: SignalData = inputs["in"]
    if x.n_channels == 0 or x.n_samples == 0:
        raise ValueError("The input has no data")
    bands = chosen_bands(p)
    for name, lo, hi in bands:
        check_band(x.fs, lo, hi, f"{BLOCK_NAME}, {name}")
    rows, pairs, labels = resolve_pairs(x, p, BLOCK_NAME)
    n_p, n_b = len(pairs), len(bands)
    unit = np.zeros((n_p, n_b), complex)
    imag_sum, imag_abs, sign_sum = np.zeros((n_p, n_b)), np.zeros((n_p, n_b)), np.zeros((n_p, n_b))
    hist = np.zeros((n_p, n_b, PHASE_BINS))
    counts = np.zeros(n_b, np.int64)
    edges = np.linspace(-np.pi, np.pi, PHASE_BINS + 1)
    pa, pb = np.array([a for a, _ in pairs]), np.array([b for _, b in pairs])
    short = 0
    for k, (_, lo, hi) in enumerate(bands):
        edge = edge_samples(x.fs, lo)
        for a, b in good_segments(x, 1, rows=rows):
            if b - a <= 2 * edge + 1:
                short += 1
                continue
            z = band_analytic(x.data[rows, a:b], x.fs, lo, hi)[:, edge:-edge]
            cross = z[pa] * np.conj(z[pb])                       # (pairs, samples)
            mag = np.abs(cross)
            ok = mag > 0
            u = np.where(ok, cross / np.where(ok, mag, 1), 0)
            unit[:, k] += u.sum(axis=1)
            im = cross.imag
            imag_sum[:, k] += im.sum(axis=1)
            imag_abs[:, k] += np.abs(im).sum(axis=1)
            sign_sum[:, k] += np.sign(im).sum(axis=1)
            phase = np.angle(cross)
            for j in range(n_p):
                hist[j, k] += np.histogram(phase[j], bins=edges)[0]
            counts[k] += z.shape[1]
    if not counts.any():
        raise ValueError(f"{BLOCK_NAME}: no clean stretch is long enough for the lowest band (it needs more than "
                         f"6 cycles between bad intervals).")
    if short:
        warn(f"{BLOCK_NAME}: some clean stretches were too short for a band (fewer than 6 cycles) and were skipped")
    n = np.maximum(counts, 1)[None, :]
    plv_v = np.abs(unit) / n
    pli_v = np.abs(sign_sum) / n
    with np.errstate(invalid="ignore", divide="ignore"):
        wpli_v = np.where(imag_abs > 0, np.abs(imag_sum) / imag_abs, np.nan)
    mean_phase = np.angle(unit)
    hist = hist / np.maximum(hist.sum(axis=2, keepdims=True), 1)
    cols = {k: [] for k in ("pair", "channel_a", "channel_b", "band", "f_lo", "f_hi", "plv", "pli", "wpli",
                            "mean_phase_rad", "samples")}
    for j, label in enumerate(labels):
        for k, (name, lo, hi) in enumerate(bands):
            cols["pair"].append(label)
            cols["channel_a"].append(x.channels[rows[pairs[j][0]]])
            cols["channel_b"].append(x.channels[rows[pairs[j][1]]])
            cols["band"].append(name)
            cols["f_lo"].append(lo)
            cols["f_hi"].append(hi)
            cols["plv"].append(round(float(plv_v[j, k]), 5) if counts[k] else np.nan)
            cols["pli"].append(round(float(pli_v[j, k]), 5) if counts[k] else np.nan)
            cols["wpli"].append(round(float(wpli_v[j, k]), 5) if counts[k] else np.nan)
            cols["mean_phase_rad"].append(round(float(mean_phase[j, k]), 5) if counts[k] else np.nan)
            cols["samples"].append(int(counts[k]))
    options = {k: v for k, v in to_dict(p).items() if k not in BandFields.__dataclass_fields__}
    step = {"op": BLOCK_NAME, "pairs": n_p, "bands": [list(b) for b in bands], **options}
    table = TableData.from_columns(cols, ids=["pair", "band"],
                                   info=["channel_a", "channel_b", "f_lo", "f_hi", "samples"],
                                   source=dict(x.source, name=BLOCK_NAME), history=list(x.history) + [step])
    view = PlvView(channels=[x.channels[r] for r in rows], pairs=list(pairs), labels=list(labels),
                   bands=[tuple(b) for b in bands], plv=plv_v, pli=pli_v, wpli=wpli_v, hist=hist, edges=edges)
    return attach_plot(table, view)
