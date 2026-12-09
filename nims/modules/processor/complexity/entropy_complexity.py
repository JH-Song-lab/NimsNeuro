"""Block: Entropy & complexity — how irregular each channel is, as numbers (nims/modlib/internal/complexity.py): sample
entropy, permutation entropy, spectral entropy, Lempel-Ziv complexity and the Hjorth parameters. Often used to
compare states (anaesthesia depth, sleep / wake, seizure / not) with one number per channel.

  * Measures: tick the ones wanted; each shows its own settings (sample entropy: pattern length m and tolerance r
    as a share of the SD; permutation entropy: order and delay; spectral entropy: the frequency range).
  * Windows: `Window` 0 = the whole recording; otherwise windows of that length every `Step` (a time course).
    Sample entropy and Lempel-Ziv count pairs / phrases: each uses at most `Most samples` of a window (its start).
  * Artifacts: bad channels are skipped; windows that overlap a bad interval are left out; for the whole
    recording each clean stretch is measured on its own and the values are averaged, weighted by length.
  * Samples that are not numbers (NaN / inf, e.g. from an Expression): treated like a bad interval of that channel —
    for the whole recording the stretches around them are measured; a window holding one gives no value (empty).
    A warning tells how many samples were left out.

Double-click the block: its settings next to the chosen measure for every channel (bars), or over time when
windows are used.

Output: table, one row per channel (and window): channel (, name), (window_start_s, window_end_s,) and the ticked
measures: sample_entropy, permutation_entropy, spectral_entropy, lempel_ziv, hjorth_activity (µV²),
hjorth_mobility (per sample), hjorth_complexity.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from nims.api import signal_bytes
from nims.api import (Pick, SignalData, TableData, attach_plot, channel_options, good_mask, good_segments, param,
                      processor, progress, split_list, to_dict, warn)
from nims.modlib.internal.complexity import (hjorth, lempel_ziv, permutation_entropy, sample_entropy,
                                             spectral_entropy)

BLOCK_NAME = "Entropy & complexity"
COLUMNS = {"sample_entropy": "Sample entropy", "permutation_entropy": "Permutation entropy",
           "spectral_entropy": "Spectral entropy", "lempel_ziv": "Lempel-Ziv complexity",
           "hjorth_activity": "Hjorth activity", "hjorth_mobility": "Hjorth mobility",
           "hjorth_complexity": "Hjorth complexity"}


@dataclass
class EntropyParams:
    sample: bool = param(True, label="Sample entropy")
    m: int = param(2, label="   Pattern length m", min=1, max=10, show=lambda p: p.sample)
    r_sd: float = param(0.2, label="   Tolerance r (× SD)", min=0.01, max=5.0, decimals=3, show=lambda p: p.sample)
    permutation: bool = param(True, label="Permutation entropy")
    order: int = param(3, label="   Order", min=2, max=8, show=lambda p: p.permutation)
    delay: int = param(1, label="   Delay (samples)", min=1, max=10000, show=lambda p: p.permutation)
    spectral: bool = param(True, label="Spectral entropy")
    f_lo: float = param(0.5, label="   From (Hz)", min=0.0, decimals=2, show=lambda p: p.spectral)
    f_hi: float = param(0.0, label="   To (Hz)", min=0.0, decimals=2, help="0 = half the sampling rate",
                        show=lambda p: p.spectral)
    lz: bool = param(True, label="Lempel-Ziv complexity")
    hjorth: bool = param(True, label="Hjorth parameters")
    window_s: float = param(0.0, label="Window (s)", min=0.0, decimals=3, help="0 = the whole recording")
    step_s: float = param(0.0, label="Step (s)", min=0.0, decimals=3, help="0 = the window length (no overlap)",
                          show=lambda p: p.window_s > 0)
    max_samples: int = param(20000, label="Most samples", min=100, max=10_000_000,
                             help="Sample entropy and Lempel-Ziv use at most this many samples of each window",
                             show=lambda p: p.sample or p.lz)
    channels: str = param("", label="Channels", help="Channels measured (nothing chosen = every good channel)",
                          pick=Pick("many", channel_options("in"), empty="all good", all_toggle=True))


@dataclass
class EntropyView:
    """What the window draws (attached to the output table)."""
    channels: list
    measures: list                                   # column names present
    starts: np.ndarray                               # window starts (s); one 0 entry for the whole recording
    windowed: bool
    values: dict = field(default_factory=dict)       # column -> (n_channels, n_windows)


def _measure(seg: np.ndarray, fs: float, p: EntropyParams) -> dict:
    out = {}
    head = seg[:p.max_samples]
    if p.sample:
        out["sample_entropy"] = sample_entropy(head, p.m, p.r_sd * float(np.std(head)))
    if p.permutation:
        out["permutation_entropy"] = permutation_entropy(seg, p.order, p.delay)
    if p.spectral:
        out["spectral_entropy"] = spectral_entropy(seg, fs, p.f_lo, p.f_hi if p.f_hi > 0 else None)
    if p.lz:
        out["lempel_ziv"] = lempel_ziv(head)
    if p.hjorth:
        out["hjorth_activity"], out["hjorth_mobility"], out["hjorth_complexity"] = hjorth(seg)
    return out


def _finite_runs(v: np.ndarray, min_len: int = 10) -> list[tuple[int, int]]:
    """Ranges [a, b) of v without NaN / inf, at least min_len samples long."""
    ok = np.isfinite(v)
    if ok.all():
        return [(0, len(v))] if len(v) >= min_len else []
    edges = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(np.int8), [0]])))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2]) if b - a >= min_len]


def _weighted(parts: list[tuple[int, dict]]) -> dict:
    keys = parts[0][1].keys() if parts else []
    out = {}
    for k in keys:
        v = np.array([d[k] for _, d in parts], float)
        w = np.array([n for n, _ in parts], float)
        ok = np.isfinite(v)
        out[k] = float(np.sum(v[ok] * w[ok]) / np.sum(w[ok])) if ok.any() else float("nan")
    return out


def memory(p: EntropyParams, inputs) -> int:
    """Bytes needed: the signal in float64 and, per channel (one at a time), the sample-entropy work on at most
    `max_samples` samples (or one window)."""
    x = inputs.get("in")
    span = x.n_samples
    if p.window_s and p.window_s > 0:
        span = min(span, int(round(p.window_s * x.fs)))
    if p.max_samples:
        span = min(span, int(p.max_samples))
    windowed = bool(p.window_s and p.window_s > 0)
    work = 750 * span if windowed else max(750 * span, 70 * x.n_samples)   # whole channels: one in float64
    return int((1.6 if windowed else 0.6) * signal_bytes(x)) + work   # windows: their measures too


@processor(BLOCK_NAME, inputs={"in": SignalData}, outputs={"table": TableData}, params=EntropyParams,
           window=BLOCK_NAME, memory=memory)
def entropy_complexity(p: EntropyParams, **inputs) -> TableData:
    """Sample, permutation and spectral entropy, Lempel-Ziv complexity and Hjorth parameters per channel."""
    x: SignalData = inputs["in"]
    if x.n_channels == 0 or x.n_samples == 0:
        raise ValueError("The input has no data")
    if not (p.sample or p.permutation or p.spectral or p.lz or p.hjorth):
        raise ValueError(f"{BLOCK_NAME}: tick at least one measure.")
    by_id = {str(c): i for i, c in enumerate(x.channels)}
    names = split_list(p.channels)
    unknown = [n for n in names if n not in by_id]
    if unknown:
        raise ValueError(f"{BLOCK_NAME}: unknown channel(s) {', '.join(unknown)}.")
    rows = [by_id[n] for n in names] if names else list(range(x.n_channels))
    bad = {str(c) for c in x.bad_channels}
    skipped = [r for r in rows if str(x.channels[r]) in bad]
    rows = [r for r in rows if str(x.channels[r]) not in bad]
    if skipped:
        warn(f"{BLOCK_NAME}: skipped {len(skipped)} bad channel(s)")
    if not rows:
        raise ValueError(f"{BLOCK_NAME}: no good channel to measure.")
    fs, n = x.fs, x.n_samples
    windowed = p.window_s > 0
    if windowed:
        win = int(round(p.window_s * fs))
        step = int(round((p.step_s if p.step_s > 0 else p.window_s) * fs))
        if win < 10 or win > n:
            raise ValueError(f"{BLOCK_NAME}: the window must be at least 10 samples and at most the recording "
                             f"({n / fs:g} s).")
        clean = good_mask(x, rows=())          # not numbers: handled per channel below
        starts = [a for a in range(0, n - win + 1, max(step, 1)) if clean[a:a + win].all()]
        dropped = len(range(0, n - win + 1, max(step, 1))) - len(starts)
        if dropped:
            warn(f"{BLOCK_NAME}: {dropped} window(s) overlapping bad intervals were left out")
        if not starts:
            raise ValueError(f"{BLOCK_NAME}: no window without a bad interval.")
    else:
        segments = good_segments(x, 10, rows=())
        if not segments:
            raise ValueError(f"{BLOCK_NAME}: no clean stretch of at least 10 samples.")
        starts = [0]
    chan_names = list(x.channel_names) if x.channel_names else []
    has_names = any(str(v) for v in chan_names)
    cols: dict = {"channel": [], "name": []}
    if windowed:
        cols["window_start_s"], cols["window_end_s"] = [], []
    results = []
    empty = _measure(np.full(32, np.nan), fs, p)          # every ticked measure, NaN
    not_numbers = 0
    for n_done, r in enumerate(rows):
        progress(n_done, len(rows), "channels")
        counted = set()                                     # windows overlap: count each sample once
        for a in starts:
            if windowed:
                v = np.asarray(x.data[r, a:a + win], np.float64)
                bad_at = np.flatnonzero(~np.isfinite(v))
                counted.update((a + bad_at).tolist())
                vals = dict(empty) if len(bad_at) else _measure(v, fs, p)
            else:
                parts = []
                for s, b in segments:
                    v = np.asarray(x.data[r, s:b], np.float64)
                    not_numbers += int(np.count_nonzero(~np.isfinite(v)))
                    parts += [(e - d, _measure(v[d:e], fs, p)) for d, e in _finite_runs(v)]
                vals = _weighted(parts) if parts else dict(empty)
            cols["channel"].append(x.channels[r])
            cols["name"].append(str(chan_names[r]) if r < len(chan_names) else "")
            if windowed:
                cols["window_start_s"].append(round(float(x.t0 + a / fs), 6))
                cols["window_end_s"].append(round(float(x.t0 + (a + win) / fs), 6))
            results.append(vals)
        not_numbers += len(counted)
    if not_numbers:
        warn(f"{BLOCK_NAME}: {not_numbers} sample(s) are not numbers (NaN / inf) and were left out"
             + (" (windows holding them give no value)" if windowed else ""))
    measures = list(results[0].keys())
    for k in measures:
        cols[k] = [float(v[k]) for v in results]
    if not has_names:
        del cols["name"]
    step_rec = {"op": BLOCK_NAME, **to_dict(p), "channels": len(rows), "windows": len(starts)}
    table = TableData.from_columns(cols, ids=[c for c in ("channel", "window_start_s") if c in cols],
                                   info=["name", "window_end_s"], source=dict(x.source, name=BLOCK_NAME),
                                   history=list(x.history) + [step_rec])
    nw = len(starts)
    view = EntropyView(channels=[x.channels[r] for r in rows], measures=measures,
                       starts=np.array([x.t0 + a / fs for a in starts]), windowed=windowed,
                       values={k: np.array(cols[k], float).reshape(len(rows), nw) for k in measures})
    return attach_plot(table, view)
