"""Block: Cross-correlation — how similar two channels are when one is shifted in time.

For each channel pair A–B, r(lag) is the normalised cross-correlation (−1 … 1; r at lag 0 is the
Pearson correlation) for lags from −max lag to +max lag. A positive lag means B follows A: if B is A
delayed by 5 ms, the peak is at +5 ms. Computed with FFTs in chunks, so long recordings stay fast
and light (nims/modlib/internal/spectral/cross_correlation.py).

  * Pairs: every pair of the chosen channels, one reference channel with each of the others, or pairs
    ticked from a list.
  * Downsample to (Hz): 0 = full rate. A lower rate (with an anti-alias filter) is much faster on
    long, high-rate recordings; the lag step becomes 1 / that rate.
  * Peak: the lag with the largest |r| (either sign), the largest r, or the most negative r.
  * Artifacts: bad channels are skipped; samples inside bad intervals are left out of the sums.

Output: one table ("table"); `Table rows` chooses its rows:
  * per pair (default): pair ("A–B"), channel_a, channel_b, peak_r, peak_lag_ms, r_zero_lag.
  * per lag: one row per pair × lag (the curves): pair, channel_a, channel_b, lag_ms, r.

Window (double-click): the block settings on the left; on the right r against the lag of one pair (pair
box) with its peak marked, redrawn whenever a setting changes. The block attaches the curves to its table
for the window (in memory only; nims/framework/core/block_plot.py).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nims.api import SignalData, TableData, attach_plot, param, processor, to_dict, warn
from nims.modlib.internal.connectivity.pairs import PairFields, pairs_text, resolve_pairs
from nims.modlib.internal.spectral.cross_correlation import cross_correlation

BLOCK_NAME = "Cross-correlation"
PEAK_ABS, PEAK_MAX, PEAK_MIN = "Largest |r|", "Largest positive r", "Most negative r"
PEAK_MODES = {PEAK_ABS: "abs", PEAK_MAX: "max", PEAK_MIN: "min"}
PER_PAIR, PER_LAG = "per pair (peak)", "per lag"
ROW_MODES = [PER_PAIR, PER_LAG]


@dataclass
class CrossCorrelationOptions:
    max_lag_ms: float = param(100.0, label="Max lag (ms)", min=0.0, decimals=3,
                              help="Lags from −max to +max are computed")
    downsample_hz: float = param(0.0, label="Downsample to (Hz)", min=0.0, decimals=1,
                                 help="0 = full rate; a lower rate is faster (lag step = 1 / rate)")
    peak: str = param(PEAK_ABS, label="Peak", choices=list(PEAK_MODES),
                      help="Which extreme of r is reported in the table and marked in the window")
    rows: str = param(PER_PAIR, label="Table rows", choices=ROW_MODES,
                      help="per pair: peak r, its lag and r at lag 0; per lag: the whole curves")


@dataclass
class CrossCorrelationParams(CrossCorrelationOptions, PairFields):   # pairs first, then the options
    pass


@dataclass
class CrossCorrelationView:
    """What the Cross-correlation window draws (attached to the output table): one row per pair."""
    pairs: list                 # ["1–2", …]
    lags: np.ndarray            # seconds
    r: np.ndarray               # (n_pairs, n_lags) −1 … 1
    fs: float                   # rate used (after any downsampling)
    peak_mode: str = "abs"      # "abs" / "max" / "min"

    def peak(self, row: int, mode: str | None = None) -> tuple[float, float]:
        """(r, lag in s) at the peak of one row: mode "abs" (largest |r|), "max" or "min"."""
        return peak_of(self.lags, self.r[row], mode or self.peak_mode)


def peak_of(lags: np.ndarray, r: np.ndarray, mode: str = "abs") -> tuple[float, float]:
    r = np.asarray(r, float)
    if not len(r):
        return float("nan"), float("nan")
    i = int(np.argmax(np.abs(r)) if mode == "abs" else np.argmax(r) if mode == "max" else np.argmin(r))
    return float(r[i]), float(lags[i])


def describe(p: CrossCorrelationParams) -> list[tuple[str, str]]:
    rate = f", at {p.downsample_hz:g} Hz" if p.downsample_hz > 0 else ""
    return [("pairs", pairs_text(p)), ("lags", f"±{p.max_lag_ms:g} ms{rate}")]


def _pairs(x, p, name) -> tuple[int, int]:
    """(rows, pairs) the block computes (all pairs of every channel when the choice cannot be resolved here)."""
    try:
        rows, pairs, _ = resolve_pairs(x, p, name)
        return len(set(rows)), len(pairs)
    except Exception:
        return x.n_channels, x.n_channels * (x.n_channels - 1) // 2


def memory(p: CrossCorrelationParams, inputs) -> int:
    """Bytes needed per sample: each channel's float64 work and each pair's correlation over the whole signal."""
    x = inputs.get("in")
    rows, pairs = _pairs(x, p, BLOCK_NAME)
    return x.n_samples * (15 * rows + 30 * pairs)


@processor(BLOCK_NAME, inputs={"in": SignalData}, outputs={"table": TableData},
           params=CrossCorrelationParams, window=BLOCK_NAME, describe=describe, memory=memory)
def cross_correlation_block(p: CrossCorrelationParams, **inputs) -> TableData:
    """Normalised cross-correlation of channel pairs within ± max lag, as a table of the peak of each pair (or
    of every lag). Double-click to choose the pairs and to see the curves."""
    x: SignalData = inputs["in"]
    if x.n_channels == 0 or x.n_samples == 0:
        raise ValueError("The input has no data")
    if p.downsample_hz > 0 and x.fs // p.downsample_hz < 2:
        warn(f"{BLOCK_NAME}: {p.downsample_hz:g} Hz is not below half the sampling rate ({x.fs:g} Hz) — "
             f"full rate used")
    rows, pairs, labels = resolve_pairs(x, p, BLOCK_NAME)
    lags, r, fs = cross_correlation(x, rows, pairs, p.max_lag_ms / 1000.0, p.downsample_hz)
    if p.max_lag_ms > 0 and len(lags) == 1:
        warn(f"{BLOCK_NAME}: the max lag is shorter than one sample at {fs:g} Hz — only lag 0")
    ids = [[x.channels[rows[a]], x.channels[rows[b]]] for a, b in pairs]
    history = list(x.history) + [{"op": BLOCK_NAME, "rate_hz": fs, **to_dict(p)}]
    mode = PEAK_MODES.get(p.peak, "abs")
    view = CrossCorrelationView(pairs=list(labels), lags=lags, r=r.astype(np.float32), fs=fs, peak_mode=mode)

    lags_ms = np.round(1000.0 * lags, 6)
    if p.rows == PER_LAG:
        n = len(lags)
        cols = {"pair": np.repeat(labels, n).tolist(), "channel_a": [a for a, _ in ids for _ in range(n)],
                "channel_b": [b for _, b in ids for _ in range(n)], "lag_ms": np.tile(lags_ms, len(labels)),
                "r": r.ravel().astype(float)}
    else:
        zero = int(np.argmin(np.abs(lags)))
        cols = {k: [] for k in ("pair", "channel_a", "channel_b", "peak_r", "peak_lag_ms", "r_zero_lag")}
        for k, label in enumerate(labels):
            peak_r, peak_lag = peak_of(lags, r[k], mode)
            cols["pair"].append(label)
            cols["channel_a"].append(ids[k][0])
            cols["channel_b"].append(ids[k][1])
            cols["peak_r"].append(peak_r)
            cols["peak_lag_ms"].append(round(1000.0 * peak_lag, 6))
            cols["r_zero_lag"].append(float(r[k, zero]))
    table = TableData.from_columns(cols, ids=[c for c in ("pair", "lag_ms") if c in cols],
                                   info=["channel_a", "channel_b"],
                                   source=dict(x.source, name=BLOCK_NAME), history=history)
    return attach_plot(table, view)
