"""Block: Stitch (channels) — append the channels of several recordings into one.

Connect files to in1, in2, ... (a new input slot appears for every connected file); their
channels are stacked in port-number order. All inputs must have the same sampling rate.
Samples are aligned by index: the output starts at in1's t0 (a warning is shown when the
inputs' t0 differ).

Length mismatch:
  * Error                — refuse.
  * Truncate to shortest — cut every input to the shortest one (default).
  * Pad with zeros       — extend shorter inputs with zeros (the padding is fake data!).

Channel ids:
  * Keep, renumber if duplicated — keep the original ids when they are unique across inputs,
    otherwise renumber 1..N (default).
  * Keep (must be unique)         — error on duplicate ids.
  * Renumber 1..N                 — always renumber.
When channels are renumbered, channels without a name get "in<k>:<original id>" as name, and
header["stitch_channels"] maps every input to its new ids.

Artifact marks: bad_channels are mapped to the new ids; bad_intervals (absolute seconds) are
moved onto in1's clock and united.

Events: the recording's events of every input are moved onto in1's clock (like bad_intervals) and joined
(events of one channel get that channel's new id, like bad_channels),
then cut to the output's span (an event running over its start or end is cut to it, one outside is
dropped; warnings). Recordings of one session often hold the same triggers: an event of in2, in3, ... that
an earlier input already has (same kind, label, and time and duration within half a sample) is kept once
(warning with the count). Events repeated inside one input are all kept.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nims.api import signal_bytes
from nims.api import EventData, SignalData, merge_intervals, param, processor, to_dict, warn
from nims.modlib.internal.editor.stitch import check_same_rate, input_label

LENGTH_MODES = ["Error", "Truncate to shortest", "Pad with zeros"]
ID_MODES = ["Keep, renumber if duplicated", "Keep (must be unique)", "Renumber 1..N"]


@dataclass
class StitchChannelsParams:
    length_mismatch: str = param("Truncate to shortest", label="Length mismatch", choices=LENGTH_MODES,
                                 help="What to do when the inputs have different numbers of samples")
    ids: str = param(ID_MODES[0], label="Channel ids", choices=ID_MODES,
                     help="Keep the original channel ids or renumber them 1..N")


def _length(xs: list[SignalData], mode: str, fs: float) -> int:
    lengths = [x.n_samples for x in xs]
    if len(set(lengths)) == 1:
        return lengths[0]
    desc = ", ".join(f"in{k}: {n} ({n / fs:.3f} s)" for k, n in enumerate(lengths, start=1))
    if mode == "Error":
        raise ValueError(f"Inputs have different lengths ({desc}). "
                         "Choose 'Truncate to shortest' or 'Pad with zeros', or cut them with Select.")
    if mode == "Pad with zeros":
        n = max(lengths)
        padded = ", ".join(f"in{k}: +{n - m} ({(n - m) / fs:.3f} s)"
                           for k, m in enumerate(lengths, start=1) if m < n)
        warn(f"Lengths differ; padded with zeros to {n} samples ({n / fs:.3f} s): {padded}")
        return n
    if mode != "Truncate to shortest":
        raise ValueError(f"Unknown length mismatch mode: {mode!r}")
    n = min(lengths)
    cut = ", ".join(f"in{k}: -{m - n} ({(m - n) / fs:.3f} s)" for k, m in enumerate(lengths, start=1) if m > n)
    warn(f"Lengths differ; truncated to the shortest {n} samples ({n / fs:.3f} s): {cut}")
    return n


def _new_ids(xs: list[SignalData], mode: str) -> tuple[list, bool]:
    """(new ids in output order, renumbered?)"""
    old = [c for x in xs for c in x.channels]
    seen, dup = set(), []
    for c in old:
        if c in seen and c not in dup:
            dup.append(c)
        seen.add(c)
    if mode == "Renumber 1..N":
        return list(range(1, len(old) + 1)), True
    if mode == "Keep (must be unique)":
        if dup:
            raise ValueError(f"Channel ids {dup} appear in more than one input. "
                             "Choose 'Renumber 1..N' or rename the channels first.")
        return old, False
    if mode != ID_MODES[0]:
        raise ValueError(f"Unknown channel id mode: {mode!r}")
    if dup:
        warn(f"Channel ids {dup} appear in more than one input: renumbered 1..{len(old)} "
             "(original ids kept in the channel names)")
        return list(range(1, len(old) + 1)), True
    return old, False


def memory(p: StitchChannelsParams, inputs) -> int:
    """Bytes needed: the joined result."""
    return int(1.2 * sum(signal_bytes(x) for x in inputs.get("in") or []))


@processor("Stitch (channels)", inputs={"in*": SignalData}, outputs={"out": SignalData},
           params=StitchChannelsParams, memory=memory)
def stitch_channels(p: StitchChannelsParams, **inputs) -> SignalData:
    """Append the channels of several recordings (port order) into one recording."""
    xs: list[SignalData] = list(inputs["in"])
    if not xs:
        raise ValueError("Connect at least one recording to in1.")
    check_same_rate(xs)
    first = xs[0]
    fs = float(first.fs)
    t0 = float(first.t0)
    if len(xs) == 1:
        warn("Only one input connected: passed through unchanged")
    offsets = [f"in{k}: {x.t0:g} s" for k, x in enumerate(xs, start=1) if abs(float(x.t0) - t0) > 0.5 / fs]
    if offsets:
        warn(f"Start times differ from in1 ({t0:g} s): {', '.join(offsets)}; "
             "aligned by sample index on in1's clock")

    n = _length(xs, p.length_mismatch, fs)
    ids, renumbered = _new_ids(xs, p.ids)

    out = np.zeros((len(ids), n), np.float32)
    names, mapping, intervals, bad_ch, electrodes, units = [], [], [], [], {}, {}
    events, n_same, n_stale = EventData(), 0, 0
    row = 0
    for k, x in enumerate(xs, start=1):
        m = min(n, x.n_samples)
        c = x.n_channels
        out[row:row + c, :m] = x.data[:, :m]
        new = ids[row:row + c]
        old_to_new = dict(zip(x.channels, new))
        own = [str(s) for s in x.channel_names] if len(x.channel_names) == c else [""] * c
        for cid, nm in zip(x.channels, own):
            names.append(nm or (f"in{k}:{cid}" if renumbered else ""))
        mapping.append({"source": input_label(x, k), "original_channels": list(x.channels), "channels": list(new)})
        bad_ch += [old_to_new[b] for b in x.bad_channels if b in old_to_new and old_to_new[b] not in bad_ch]
        electrodes.update(x.renumber_electrodes(old_to_new))
        units.update({str(old_to_new[c]): x.unit_of(c) for c in x.channels if x.unit_of(c) != first.unit})
        shift = t0 - float(x.t0)
        intervals += [[a + shift, b + shift] for a, b in x.bad_intervals]
        moved, stale = x.events.shifted(shift).renumbered(old_to_new)
        n_stale += stale
        same = moved.matching(events, 0.5 / fs)
        n_same += int(same.sum())
        events = EventData.combine([events, moved.take(~same)])
        row += c

    total = events.n_events
    events, n_cut = events.within(t0, t0 + n / fs)
    if n_same:
        warn(f"Stitch (channels): {n_same} event(s) already in an earlier input (same kind, label and time) "
             f"were kept once")
    if n_cut:
        warn(f"Stitch (channels): {n_cut} event(s) running over the start or end of the output were cut to it "
             f"(their start or duration changed)")
    if n_stale:
        warn(f"Stitch (channels): {n_stale} event(s) of channels not in their recording were left out")
    if total - events.n_events:
        warn(f"Stitch (channels): {total - events.n_events} event(s) outside the output were left out")
    header = dict(first.header)
    header["stitch_channels"] = mapping
    step = {"op": "Stitch (channels)", **to_dict(p), "sources": [m["source"] for m in mapping]}
    return first.derive(out, step, t0=t0, channels=ids, channel_names=names if any(names) else [],
                        header=header, bad_intervals=merge_intervals(intervals), bad_channels=bad_ch,
                        electrodes=electrodes, channel_units=units,
                        events=EventData.combine([events], source=first.events.source, history=first.events.history))
