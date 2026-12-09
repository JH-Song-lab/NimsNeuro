"""Block: Resample — change a recording to any sampling rate, higher or lower.

Set the new rate in Hz, or connect another signal to the optional "match" input to use its rate
(e.g. to put an LFP recorded at 1 kHz and a signal recorded at 24 414 Hz on the same rate before
comparing them; the "New rate" setting is then hidden).

How: the ratio new / old rate is written as a fraction up / down (at most 4096 / 4096, e.g.
1000 → 250 Hz = 1 / 4, 24 414.0625 → 1000 Hz = 128 / 3125) and scipy.signal.resample_poly inserts
up − 1 zeros between samples, low-pass filters (a linear-phase FIR with a Kaiser window, cut at the
lower of the two Nyquist frequencies, so it is anti-aliased when going down and removes the images
when going up) and keeps every down-th sample. The filter has no delay, so the first output sample is
still at the first input time (t0 kept). The ends are padded with a straight line fitted to the data
(padtype "line"), so a DC offset does not droop at the edges. A warning shows the achieved rate when
it differs from the requested one.

Kept unchanged: t0, the recording's events, artifact (bad) intervals and bad channels — they are in
seconds, so they stay valid at the new rate — and the channel numbers / names.

Upsampling makes the samples finer but adds no information above the old Nyquist frequency.

Resample vs Downsample: Downsample only lowers the rate (by an integer factor or to a target rate)
and offers other methods (IIR decimate, or picking every Nth sample without a filter). Resample goes
both ways, can follow another signal's rate, and always uses the polyphase anti-alias filter.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy import signal

from nims.api import signal_bytes
from nims.api import SignalData, param, processor, to_dict, warn
from nims.modlib.internal.common import per_channel

BLOCK_NAME = "Resample"
MAX_DENOMINATOR = 4096   # largest up / down of the rational ratio


@dataclass
class ResampleParams:
    target_fs: float = param(1000.0, label="New rate (Hz)", min=0.001, decimals=3,
                             help="Sampling rate of the output (higher or lower than the input)",
                             show=lambda p, ports: "match" not in ports)


def ratio(fs: float, target_fs: float) -> tuple[int, int]:
    """(up, down) with up / down ≈ target_fs / fs, both at most MAX_DENOMINATOR."""
    r = Fraction(target_fs) / Fraction(fs)
    best = r.limit_denominator(MAX_DENOMINATOR)
    if best.numerator > MAX_DENOMINATOR:        # upsampling by a large ratio: limit the numerator too
        best = 1 / (1 / r).limit_denominator(MAX_DENOMINATOR)
    if best.numerator == 0:
        raise ValueError(f"New rate {target_fs:g} Hz is too low for fs = {fs:g} Hz "
                         f"(at most 1/{MAX_DENOMINATOR} of the input rate).")
    if best.numerator > MAX_DENOMINATOR:
        raise ValueError(f"New rate {target_fs:g} Hz is too high for fs = {fs:g} Hz "
                         f"(at most {MAX_DENOMINATOR} × the input rate).")
    return best.numerator, best.denominator


def _target(p: ResampleParams, inputs) -> float:
    match = inputs.get("match")
    return float(match.fs) if match is not None else float(p.target_fs)


def output(p: ResampleParams, inputs) -> tuple[int, int, float]:
    x = inputs.get("in")
    fs = _target(p, inputs)
    return x.n_channels * int(round(x.n_samples * fs / x.fs)) * 4, x.n_channels, fs


def memory(p: ResampleParams, inputs) -> int:
    """Bytes needed: the result (twice while it is made) and a part of the input; nothing at the same rate."""
    x = inputs.get("in")
    if abs(_target(p, inputs) - x.fs) < 1e-9 * x.fs:
        return 0
    return int(2.2 * output(p, inputs)[0] + 0.3 * signal_bytes(x)) + 8 * x.n_samples   # + one channel's work


@processor(BLOCK_NAME, inputs={"in": SignalData, "match?": SignalData}, outputs={"out": SignalData},
           params=ResampleParams, memory=memory, output=output)
def resample(p: ResampleParams, **inputs) -> SignalData:
    """Change the sampling rate to any value (up or down, anti-aliased), or to the rate of the signal on the
    'match' input. Keeps t0, events and artifact intervals."""
    x: SignalData = inputs["in"]
    like: SignalData | None = inputs.get("match")
    if not x.fs or x.fs <= 0:
        raise ValueError("Input has no valid sampling rate.")
    if like is not None:
        if not like.fs or like.fs <= 0:
            raise ValueError("The signal on the 'match' input has no valid sampling rate.")
        requested, source = float(like.fs), "match"
    else:
        if p.target_fs <= 0:
            raise ValueError("New rate must be positive.")
        requested, source = float(p.target_fs), "setting"
    up, down = ratio(x.fs, requested)
    fs_out = x.fs * up / down
    if abs(fs_out - requested) > 1e-9 * requested:
        warn(f"Requested {requested:g} Hz, achieved {fs_out:.6g} Hz (ratio {up}/{down}).")

    if up == down:
        y = np.asarray(x.data, np.float32)
    elif x.n_samples == 0:
        y = np.zeros((x.n_channels, 0), np.float32)
    else:
        y = per_channel(x.data, lambda row: signal.resample_poly(row, up, down, padtype="line"))
    step = {"op": BLOCK_NAME, **to_dict(p), "rate_from": source, "up": up, "down": down,
            "fs_in": x.fs, "fs_out": fs_out}
    return x.derive(y, step, fs=fs_out)
