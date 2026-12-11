"""Block: Granger causality — for each channel pair, does one channel's past help predict the other beyond the
other's own past (both directions)? nims/modlib/internal/spectral/granger.py.

Each pair is modelled as a bivariate autoregressive (VAR) process of order `Model order` (fixed, or the best by
BIC up to `Highest order`); each clean stretch is z-scored on its own and lags never reach across bad intervals.
  * Time domain: GC = ln(error predicting A from A's past / from A's and B's past) — 0 = B adds nothing — with an
    F-test (p-value).
  * Spectral (Geweke): GC per frequency, and its mean over each chosen band.
Pairs and bands are chosen as in Coherence. Granger causality is about prediction, not about one area driving
another: a common input reaching the two with different delays also gives it, and filtering or a much higher
sampling rate than the rhythms of interest distorts it — downsample first (Downsample block) so that the model
order covers the delays of interest (order / sampling rate = the longest lag modelled).

Double-click the block: its settings next to the spectral GC of the chosen pair in both directions (bands shaded);
the line above gives the time-domain GC and p-values.

Output: table — `Table rows`: per direction: pair, source, target, order, gc, f_stat, p_value; per direction × band:
the same plus band, f_lo, f_hi, spectral_gc (band mean); or per frequency: pair, source, target, freq_hz,
spectral_gc.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from nims.api import SignalData, TableData, attach_plot, good_segments, param, processor, progress, to_dict, warn
from nims.modlib.internal.connectivity.pairs import PairFields, pairs_text, resolve_pairs
from nims.modlib.internal.spectral.band_fields import BandFields, bands_text, chosen_bands
from nims.modlib.internal.spectral.granger import fit_pair, order_by_bic, spectral, time_domain

BLOCK_NAME = "Granger causality"
FIXED, BIC = "Fixed", "Best by BIC"
PER_DIRECTION, PER_BAND, PER_FREQ = "per direction", "per direction × band", "per frequency"
N_FREQS = 256
BAND_POINTS = 16      # points per band for band rows


@dataclass
class GrangerOptions:
    order_mode: str = param(BIC, label="Model order", choices=[FIXED, BIC],
                            help="A fixed number of past samples, or the best number by BIC")
    order: int = param(10, label="Order (samples)", min=1, max=500, show=lambda p: p.order_mode == FIXED)
    max_order: int = param(30, label="Highest order (samples)", min=1, max=500, show=lambda p: p.order_mode == BIC)
    rows: str = param(PER_DIRECTION, label="Table rows", choices=[PER_DIRECTION, PER_BAND, PER_FREQ],
                      help="Time-domain GC per direction, its spectral form per band, or per frequency")


@dataclass
class GrangerParams(BandFields, GrangerOptions, PairFields):     # pairs, options, then bands
    pass


@dataclass
class GrangerView:
    """What the window draws (attached to the output table): per pair both directions."""
    labels: list                                   # "A–B"
    ends: list                                     # [(a, b)] channel ids
    freqs: np.ndarray
    ab: np.ndarray                                 # (n_pairs, n_freqs) GC A → B
    ba: np.ndarray                                 # (n_pairs, n_freqs) GC B → A
    time: list = field(default_factory=list)       # [(gc a→b, p a→b, gc b→a, p b→a, order)]
    bands: list = field(default_factory=list)


def describe(p: GrangerParams) -> list[tuple[str, str]]:
    order = f"{p.order} samples" if p.order_mode == FIXED else f"BIC ≤ {p.max_order}"
    return [("pairs", pairs_text(p)), ("order", order),
            ("bands", bands_text(p) if p.rows == PER_BAND else p.rows)]


def _pairs(x, p, name) -> tuple[int, int]:
    """(rows, pairs) the block computes (all pairs of every channel when the choice cannot be resolved here)."""
    try:
        rows, pairs, _ = resolve_pairs(x, p, name)
        return len(set(rows)), len(pairs)
    except Exception:
        return x.n_channels, x.n_channels * (x.n_channels - 1) // 2


def memory(p: GrangerParams, inputs) -> int:
    """Bytes needed: the clean stretches of every chosen channel in float64, and for one pair at a time the lagged
    design matrix (2·order + 2 columns of float64 per sample) and its QR / least-squares copies."""
    x = inputs.get("in")
    rows, _ = _pairs(x, p, BLOCK_NAME)
    cols = 2 * (p.order if p.order_mode == FIXED else p.max_order) + 2
    per = 22 if p.order_mode == FIXED else 34
    return x.n_samples * (per * cols + 60 + 9 * rows)


@processor(BLOCK_NAME, inputs={"in": SignalData}, outputs={"table": TableData}, params=GrangerParams,
           window=BLOCK_NAME, describe=describe, memory=memory)
def granger(p: GrangerParams, **inputs) -> TableData:
    """Time-domain and spectral Granger causality between channel pairs, both directions."""
    x: SignalData = inputs["in"]
    if x.n_channels == 0 or x.n_samples == 0:
        raise ValueError("The input has no data")
    bands = chosen_bands(p) if p.rows == PER_BAND else chosen_bands(p, check=False)
    rows, pairs, labels = resolve_pairs(x, p, BLOCK_NAME)
    top = p.order if p.order_mode == FIXED else p.max_order
    segs = good_segments(x, top + 2, rows=sorted(set(rows)))
    if not segs:
        raise ValueError(f"{BLOCK_NAME}: no clean stretch is longer than the model order ({top} samples).")
    data = {}
    for r in set(rows):
        parts = []
        for a, b in segs:
            v = np.asarray(x.data[r, a:b], np.float64)
            sd = v.std()
            parts.append((v - v.mean()) / sd if sd > 0 else v * 0.0)
        data[r] = parts
    freqs = np.linspace(0, x.fs / 2, N_FREQS)
    # band rows: each band on its own grid (the common grid has no point inside Delta at 5 kHz), below Nyquist
    band_f = [np.linspace(lo, min(hi, x.fs / 2), BAND_POINTS) if lo < x.fs / 2 else np.zeros(0)
              for _, lo, hi in bands] if p.rows == PER_BAND else []
    band_gc = []                                   # per pair: (means A → B, means B → A) per band
    ab, ba, times, ends = [], [], [], []
    for n_done, (i, j) in enumerate(pairs):
        progress(n_done, len(pairs), "channel pairs")
        ra, rb = rows[i], rows[j]
        segments = [np.vstack([u, v]) for u, v in zip(data[ra], data[rb])]
        order = p.order if p.order_mode == FIXED else order_by_bic(segments, p.max_order)
        try:
            fit = fit_pair(segments, order)
        except ValueError as e:
            raise ValueError(f"{BLOCK_NAME}: pair {labels[len(ab)]}: {e}.") from None
        td = time_domain(fit)
        sp = spectral(fit, freqs, x.fs)
        ab.append(sp["0→1"])
        ba.append(sp["1→0"])
        if band_f:
            means = []
            for key in ("0→1", "1→0"):
                means.append([float(np.nanmean(spectral(fit, f, x.fs)[key])) if len(f) else np.nan for f in band_f])
            band_gc.append(means)
        times.append((td["0→1"][0], td["0→1"][2], td["1→0"][0], td["1→0"][2], order, td["0→1"][1], td["1→0"][1]))
        ends.append((x.channels[ra], x.channels[rb]))
    ab, ba = np.array(ab), np.array(ba)
    if p.order_mode == BIC and any(t[4] == p.max_order for t in times):
        warn(f"{BLOCK_NAME}: the best order reached the highest allowed ({p.max_order}) for some pairs — allow a "
             f"higher order, or downsample first")
    if p.rows == PER_FREQ:
        cols = {k: [] for k in ("pair", "source", "target", "freq_hz", "spectral_gc")}
        for k, (a, b) in enumerate(ends):
            for src, dst, curve in ((a, b, ab[k]), (b, a, ba[k])):
                cols["pair"] += [labels[k]] * len(freqs)
                cols["source"] += [src] * len(freqs)
                cols["target"] += [dst] * len(freqs)
                cols["freq_hz"] += [float(f) for f in freqs]
                cols["spectral_gc"] += [float(v) for v in curve]
    else:
        keys = ["pair", "source", "target", "order", "gc", "f_stat", "p_value"]
        if p.rows == PER_BAND:
            keys += ["band", "f_lo", "f_hi", "spectral_gc"]
        cols = {k: [] for k in keys}
        for k, (a, b) in enumerate(ends):
            g_ab, p_ab, g_ba, p_ba, order, f_ab, f_ba = times[k]
            for d, (src, dst, gc, F, pv) in enumerate(((a, b, g_ab, f_ab, p_ab), (b, a, g_ba, f_ba, p_ba))):
                for i_band, (name, lo, hi) in enumerate(bands if p.rows == PER_BAND else [(None, 0, 0)]):
                    cols["pair"].append(labels[k])
                    cols["source"].append(src)
                    cols["target"].append(dst)
                    cols["order"].append(int(order))
                    cols["gc"].append(float(gc))
                    cols["f_stat"].append(float(F))
                    cols["p_value"].append(float(pv))
                    if p.rows == PER_BAND:
                        cols["band"].append(name)
                        cols["f_lo"].append(lo)
                        cols["f_hi"].append(hi)
                        cols["spectral_gc"].append(band_gc[k][d][i_band])
    options = {k: v for k, v in to_dict(p).items() if k not in BandFields.__dataclass_fields__}
    step = {"op": BLOCK_NAME, "pairs": len(pairs), "bands": [list(b) for b in bands], **options}
    table = TableData.from_columns(cols, ids=[c for c in ("source", "target", "band", "freq_hz") if c in cols],
                                   info=["pair", "order", "f_lo", "f_hi"], source=dict(x.source, name=BLOCK_NAME),
                                   history=list(x.history) + [step])
    view = GrangerView(labels=list(labels), ends=ends, freqs=freqs, ab=ab, ba=ba,
                       time=[t[:5] for t in times], bands=[tuple(b) for b in bands])
    return attach_plot(table, view)
