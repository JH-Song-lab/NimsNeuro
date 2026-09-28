"""Block: Stitch (time) — join recordings with the same channels one after another in time.

Connect files to in1, in2, ... (a new input slot appears for every connected file); they are
joined in port-number order. All inputs must have the same sampling rate and the same channel
ids. If the ids are the same but in a different order, rows are reordered to in1's order.

The output starts at in1's t0; input k continues right after input k-1 (its own t0 is ignored).
Artifact marks (bad_intervals, absolute seconds) are shifted onto the new timeline, and
bad_channels are united. header["stitch_segments"] lists where each input landed:
[{"source": name, "start_s": ..., "end_s": ..., "samples": ...}, ...].

Each join is a jump in the signal, and filters ring around it. With "Mark joins" on, a guard
interval of +/- join_guard_ms around every join is added to bad_intervals, so downstream blocks
that respect artifact marks (spike detection, PSD, statistics) skip those edge transients.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nims.core.params import param, to_dict
from nims.core.registry import processor
from nims.core.warnings import warn
from nims.data import SignalData
from nims.data.annotations import merge_intervals


@dataclass
class StitchTimeParams:
    mark_joins: bool = param(True, label="Mark joins as artifacts",
                             help="Add a bad interval around every join so filter edge transients "
                                  "can be excluded downstream")
    join_guard_ms: float = param(10.0, label="Join guard (ms)", min=0.0, decimals=2,
                                 help="Half-width of the bad interval marked on each side of a join")


def _label(x: SignalData, k: int) -> str:
    return str(x.source.get("name") or f"in{k}")


def _check_fs(xs: list[SignalData]):
    fs0 = float(xs[0].fs)
    if any(abs(float(x.fs) - fs0) > 1e-9 * max(1.0, fs0) for x in xs[1:]):
        rates = ", ".join(f"in{k + 1}: {x.fs:g} Hz" for k, x in enumerate(xs))
        raise ValueError(f"Sampling rates differ ({rates}). Resample the inputs to the same rate first.")


def _rows_in_order(x: SignalData, ids: list, k: int, ref_label: str) -> list[int] | None:
    """Row indices of `x` in the channel order `ids`; None when already in that order."""
    if list(x.channels) == ids:
        return None
    if set(x.channels) != set(ids) or len(x.channels) != len(ids):
        missing = [c for c in ids if c not in set(x.channels)]
        extra = [c for c in x.channels if c not in set(ids)]
        parts = []
        if missing:
            parts.append(f"missing {missing}")
        if extra:
            parts.append(f"extra {extra}")
        detail = "; ".join(parts) or f"{len(x.channels)} vs {len(ids)} channels"
        raise ValueError(f"Channels of in{k} do not match {ref_label} ({detail}). "
                         "Time stitching needs the same channels in every input — use Select first.")
    index = {c: i for i, c in enumerate(x.channels)}
    warn(f"in{k}: channel order differs from in1, reordered to in1's order")
    return [index[c] for c in ids]


@processor("Stitch (time)", inputs={"in*": SignalData}, outputs={"out": SignalData},
           params=StitchTimeParams, category="Data Editor")
def stitch_time(p: StitchTimeParams, **inputs) -> SignalData:
    """Join recordings with the same channels one after another in time (port order)."""
    xs: list[SignalData] = list(inputs["in"])
    if not xs:
        raise ValueError("Connect at least one recording to in1.")
    _check_fs(xs)
    first = xs[0]
    fs = float(first.fs)
    ids = list(first.channels)
    if len(xs) == 1:
        warn("Only one input connected: passed through unchanged")

    rows = [_rows_in_order(x, ids, k + 1, "in1") for k, x in enumerate(xs)]
    names0 = [str(n) for n in first.channel_names]
    for k, (x, r) in enumerate(zip(xs[1:], rows[1:]), start=2):
        names = [str(n) for n in x.channel_names]
        if names and r is not None and len(names) == len(r):
            names = [names[i] for i in r]
        if names and names0 and names != names0:
            warn(f"in{k}: channel names differ from in1; in1's names are kept")

    total = sum(x.n_samples for x in xs)
    out = np.empty((len(ids), total), np.float32)
    t0 = float(first.t0)
    segments, intervals, bad_ch = [], [], []
    pos = 0
    for k, (x, r) in enumerate(zip(xs, rows), start=1):
        n = x.n_samples
        out[:, pos:pos + n] = x.data if r is None else x.data[r]
        start, end = t0 + pos / fs, t0 + (pos + n) / fs
        segments.append({"source": _label(x, k), "start_s": start, "end_s": end, "samples": int(n)})
        shift = start - float(x.t0)
        for a, b in x.bad_intervals:
            a2, b2 = max(start, a + shift), min(end, b + shift)
            if b2 > a2:
                intervals.append([a2, b2])
        bad_ch += [c for c in x.bad_channels if c not in bad_ch]
        pos += n

    guard = p.join_guard_ms / 1000.0
    if p.mark_joins and guard > 0 and len(segments) > 1:
        t_end = t0 + total / fs
        for seg in segments[1:]:
            j = seg["start_s"]
            intervals.append([max(t0, j - guard), min(t_end, j + guard)])

    header = dict(first.header)
    header["stitch_segments"] = segments
    step = {"op": "Stitch (time)", **to_dict(p), "sources": [s["source"] for s in segments]}
    return first.derive(out, step, t0=t0, channels=ids, channel_names=list(first.channel_names),
                        header=header, bad_intervals=merge_intervals(intervals), bad_channels=bad_ch)
