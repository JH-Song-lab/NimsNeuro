"""Block: Saturation blanking — replace the samples where the signal saturates (amplifier or ADC at its limit).

A sample is saturated when its value goes past the level (`Direction`: either sign, only positive, only
negative):

  * Above a level (µV): |value| ≥ the level you give (e.g. the amplifier's input range).
  * Flat at the channel's limit: the recording stuck at its rail, without knowing the rail in µV — |value| ≥
    `% of the largest value` of that channel's largest |value| AND the same value held for at least `Flat for`
    samples in a row (clipping is flat; the rounded top of a real wave is not, so a clean channel is left alone).

Every saturated stretch is widened by `before` / `after` ms (the amplifier recovers slowly) and replaced, like
Stim artifact removal does around pulses: linear interpolation, a smooth cubic join (PCHIP on `context` ms on both
sides), the mean of the surrounding samples, or zero. `Blank`: only on the channel that saturated, or on every
channel at the same time (a whole-headstage saturation, e.g. a movement or a stimulation pulse).
`Mark as bad intervals` also adds the blanked stretches to the bad time intervals, so later blocks (spike
detection, spectra, statistics) leave them out. Bad channels are left as they are (not searched, not blanked).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nims.api import signal_bytes
from nims.api import SignalData, annotate, good_rows, param, processor, to_dict, warn, warn_not_microvolt
from nims.modlib.internal.preprocess.blanking import CUBIC, LINEAR, MEAN, ZERO, merge_windows, remove_windows

BLOCK_NAME = "Saturation blanking"
LEVEL, OWN_LIMIT = "Above a level (µV)", "Flat at the channel's limit"
BOTH, POSITIVE, NEGATIVE = "Both signs", "Positive only", "Negative only"
PER_CHANNEL, ALL_CHANNELS = "Only the saturated channel", "Every channel"


@dataclass
class SaturationBlankingParams:
    mode: str = param(LEVEL, label="Saturated when", choices=[LEVEL, OWN_LIMIT],
                      help="A fixed level in µV, or close to the largest value the channel reaches (its rail)")
    level_uv: float = param(5000.0, label="Level (µV)", min=0.0, decimals=1,
                            help="Samples at or past this value are saturated",
                            show=lambda p: p.mode == LEVEL)
    percent: float = param(99.0, label="% of the largest value", min=50.0, max=100.0, decimals=2,
                           help="Samples at or past this share of the channel's largest |value| are saturated",
                           show=lambda p: p.mode == OWN_LIMIT)
    min_flat: int = param(3, label="Flat for (samples)", min=2, max=100000,
                          help="The value has to stay exactly the same this many samples in a row",
                          show=lambda p: p.mode == OWN_LIMIT)
    direction: str = param(BOTH, label="Direction", choices=[BOTH, POSITIVE, NEGATIVE])
    before_ms: float = param(0.5, label="Before (ms)", min=0.0, decimals=3,
                             help="Also blank this long before each saturated stretch")
    after_ms: float = param(2.0, label="After (ms)", min=0.0, decimals=3,
                            help="Also blank this long after each saturated stretch (amplifier recovery)")
    method: str = param(LINEAR, label="Replace with", choices=[LINEAR, CUBIC, MEAN, ZERO])
    context_ms: float = param(1.0, label="Context (ms)", min=0.0, decimals=3,
                              help="Cubic / Mean: length of data used on each side",
                              show=lambda p: p.method in (CUBIC, MEAN))
    blank: str = param(PER_CHANNEL, label="Blank", choices=[PER_CHANNEL, ALL_CHANNELS],
                       help="Only where a channel saturated, or every channel at those times")
    mark_bad: bool = param(False, label="Mark as bad intervals",
                           help="Also add the blanked stretches to the bad time intervals")


def saturated(row: np.ndarray, p: SaturationBlankingParams) -> np.ndarray:
    """Boolean per sample of one channel: past the level in the chosen direction."""
    v = np.asarray(row, np.float64)
    if p.mode == OWN_LIMIT:
        finite = np.abs(v[np.isfinite(v)])
        top = float(finite.max()) if finite.size else 0.0
        if top <= 0:
            return np.zeros(len(v), bool)
        level = top * p.percent / 100.0
    else:
        level = float(p.level_uv)
        if level <= 0:
            raise ValueError("Saturation blanking: set a level above 0 µV.")
    if p.direction == POSITIVE:
        past = v >= level
    elif p.direction == NEGATIVE:
        past = v <= -level
    else:
        past = np.abs(v) >= level
    return past & flat_runs(v, p.min_flat) if p.mode == OWN_LIMIT else past


def flat_runs(v: np.ndarray, min_len: int) -> np.ndarray:
    """True on samples inside a run of at least `min_len` identical values in a row."""
    n = len(v)
    out = np.zeros(n, bool)
    if n == 0:
        return out
    change = np.concatenate([[True], v[1:] != v[:-1]])
    starts = np.flatnonzero(change)
    lengths = np.diff(np.concatenate([starts, [n]]))
    for a, k in zip(starts[lengths >= min_len], lengths[lengths >= min_len]):
        out[a:a + k] = True
    return out


def stretches(mask: np.ndarray, before: int, after: int) -> tuple[np.ndarray, np.ndarray]:
    """[start, end) sample windows of the True stretches, widened by before / after samples and merged."""
    if not mask.any():
        z = np.zeros(0, np.int64)
        return z, z
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    n = len(mask)
    return merge_windows(np.clip(s - before, 0, n), np.clip(e + after, 0, n))


def memory(p: SaturationBlankingParams, inputs) -> int:
    """Bytes needed: the result, the masks and one channel's work; blanking every channel holds more copies."""
    x = inputs.get("in")
    copies = 3.5 if p.blank == "Every channel" else 1.5
    return int(copies * signal_bytes(x)) + 20 * x.n_samples


@processor(BLOCK_NAME, inputs={"in": SignalData}, outputs={"out": SignalData},
           params=SaturationBlankingParams, memory=memory)
def saturation_blanking(p: SaturationBlankingParams, **inputs) -> SignalData:
    """Replace the stretches where the signal saturates (interpolation, mean of the surroundings or zero)."""
    x: SignalData = inputs["in"]
    n = x.n_samples
    if n == 0 or x.n_channels == 0:
        raise ValueError("Empty signal.")
    if p.mode == LEVEL:
        warn_not_microvolt(x, "Saturation blanking", "the level")
    before = int(round(p.before_ms * x.fs / 1000.0))
    after = int(round(p.after_ms * x.fs / 1000.0))
    ctx = int(round(p.context_ms * x.fs / 1000.0))
    rows = good_rows(x)
    masks = {r: saturated(x.data[r], p) for r in rows}
    y = np.array(x.data, dtype=np.float32, copy=True)
    windows = []                    # (start, end) sample windows actually blanked, every channel
    per_channel = {}
    if p.blank == ALL_CHANNELS:
        anywhere = np.zeros(n, bool)
        for m in masks.values():
            anywhere |= m
        s, e = stretches(anywhere, before, after)
        if len(s):
            y[rows] = remove_windows(x.data[rows], s, e, p.method, ctx)
            windows = list(zip(s.tolist(), e.tolist()))
        per_channel = {x.channels[r]: int(masks[r].sum()) for r in rows if masks[r].any()}
    else:
        for r, m in masks.items():
            s, e = stretches(m, before, after)
            if len(s):
                y[r:r + 1] = remove_windows(x.data[r:r + 1], s, e, p.method, ctx)
                windows += list(zip(s.tolist(), e.tolist()))
                per_channel[x.channels[r]] = int(m.sum())
    if windows:
        all_s, all_e = merge_windows(np.array([a for a, _ in windows]), np.array([b for _, b in windows]))
        blanked = int((all_e - all_s).sum())
    else:
        all_s = all_e = np.zeros(0, np.int64)
        blanked = 0
    if blanked > 0.2 * n:
        warn(f"{BLOCK_NAME}: {blanked / n:.0%} of the recording was replaced — the level may be too low.")
    step = {"op": BLOCK_NAME, **to_dict(p), "stretches": len(windows), "saturated_samples": per_channel,
            "replaced_fraction": round(blanked / n, 6)}
    out = x.derive(y, step)
    if p.mark_bad and len(all_s):
        out = annotate(out, intervals=[[x.t0 + a / x.fs, x.t0 + b / x.fs] for a, b in zip(all_s, all_e)])
    return out
