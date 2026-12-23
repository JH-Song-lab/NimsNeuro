"""Block: Channel editor — split the channels into outputs, one output port per group.

Edited in its window (double-click the block, or "Edit…" on it): one list of channels per output,
with their order and names; virtual channels (A − B, A + B, mean) are added from drop-downs. The
block face shows a summary per output. The lists are stored as text in the `groups` parameter.
Outputs are separated by ";", the channels of one output by "," (written order is kept):

    "1-8; 9-16; 20,18,19"              → out1 = ids 1..8, out2 = ids 9..16, out3 = ids 20, 18, 19
    "all"                              → out1 = every channel (default)
    "1-4, ch1-ch2, Diff=ch3-ch4; 5-8"  → out1 = 1..4 + two virtual channels, out2 = 5..8
    "ch1 - mean(ch1:ch8), (ch2+ch3)/2" → virtual channels (re-referencing, averages, …)
    "Ref=3, CA1=5"                     → channels 3 and 5 named "Ref" and "CA1" in this output

Item syntax (channel ids, "all", names, expressions): see nims/modlib/internal/channels/channel_expr.py. "1-8" is a
RANGE; the difference of channels 1 and 2 is written "ch1-ch2".

The same channel may appear in several outputs (it is copied). Outputs nobody connects to are simply
dropped, so leaving an output unconnected removes those channels from the pipeline.

  * rename:   "1=Ref, 2=CA1a" sets channel names by *input* channel id (applied in every output).
  * renumber: ids become 1..n inside each output; a channel without a name is then named after its
              original id, so channel_label() shows e.g. "1 (20)".
  * rest:     adds a last output with every channel not listed in any output (input order).

Virtual channels get new ids after the largest input id (or 1..n with renumbering), are named after
their expression (or "Name=" prefix) and are marked bad when a channel they read is bad.
Bad channel marks follow their channel; bad time intervals are kept as they are. Events of one channel
(e.g. a stimulation on channel 5) follow their channel too (new id, copied with it); those of a channel in
no output are dropped (warning). Common events (triggers, key presses) go to every output unchanged. The number of output
ports only depends on the number of ";"-separated groups (+1 for rest), so the ports stay stable while
a group is still being typed.

A recording still in its file (FileArray, large recordings): an output of real channels only is the same file
with those channels (nothing is read here); an output with virtual channels is computed in time pieces that
follow the file's blocks, reading every channel of a piece once (virtual channels are sample-by-sample sums,
differences and means, so the pieces give exactly the values of computing it whole).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nims.api import LazyArray, SignalData, param, processor, progress, to_dict, warn
from nims.modlib.internal.channels.channel_expr import (Lookup, evaluate, id_range_text, item_rows, parse_item,
                                                        parse_items, split_top)

BLOCK_NAME = "Channel editor"


@dataclass
class ChannelEditorParams:
    groups: str = param("all", label="Outputs", hidden=True,
                        help='Outputs separated by ";", channels by ",": "1-8; 9-16; Ref=20, 18, ch1-ch2"')
    rename: str = param("", label="Rename", hidden=True,
                        help='Channel names by input id in every output, e.g. "1=Ref, 2=CA1a"')
    renumber: bool = param(False, label="Renumber 1..n", hidden=True,
                           help="Renumber channel ids 1..n in each output")
    rest: bool = param(False, label="Rest output", hidden=True,
                       help="Add a last output with every channel not in a group")


def group_texts(text: str) -> list[str]:
    """The ";"-separated output texts (empty text = one output with all channels). Never raises."""
    parts = [s for s in split_top(str(text or ""), ";") if s]
    return parts or ["all"]


def _port_names(p: ChannelEditorParams) -> list[str]:
    n = len(group_texts(p.groups)) + (1 if p.rest else 0)
    return [f"out{i + 1}" for i in range(n)]


def _outputs(p: ChannelEditorParams) -> dict:
    try:
        names = _port_names(p)
    except Exception:  # called while the user types: never raise here
        names = ["out1"]
    return {n: SignalData for n in names}


def _parse_rename(text: str) -> dict[str, str]:
    """ "1=Ref, 2=CA1a" -> {"1": "Ref", "2": "CA1a"} (keys are id text)."""
    out: dict[str, str] = {}
    for item in str(text or "").replace(";", ",").split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f'Channel editor: cannot read rename entry "{item}". Use "id=name", e.g. "1=Ref".')
        key, name = (s.strip() for s in item.split("=", 1))
        if not key:
            raise ValueError(f'Channel editor: rename entry "{item}" has no channel id.')
        out[key] = name
    return out


def plan(p: ChannelEditorParams, ids: list, names: list) -> list[list[tuple]]:
    """Per output, its columns: ("real", row, name) or ("virtual", Item, rows read). Raises ValueError.

    Needs only the channel list (no samples), so the editor window can preview the outputs."""
    lookup = Lookup(ids, names)
    out: list[list[tuple]] = []
    for gi, text in enumerate(group_texts(p.groups), start=1):
        where = f"Channel editor, output {gi}"
        cols: list[tuple] = []
        for item in parse_items(text, where):
            if item.virtual:
                cols.append(("virtual", item, item_rows(item, lookup, where)))
            else:
                cols += [("real", r, item.name) for r in item_rows(item, lookup, where)]
        real = [c[1] for c in cols if c[0] == "real"]
        dup = [ids[r] for r in dict.fromkeys(real) if real.count(r) > 1]
        if dup and not p.renumber:
            raise ValueError(f"{where}: channel ids {dup} appear twice. "
                             f"Remove the duplicates or turn on renumbering.")
        out.append(cols)
    if p.rest:
        listed = {c[1] for cols in out for c in cols if c[0] == "real"}
        out.append([("real", r, "") for r in range(len(ids)) if r not in listed])
    return out


def describe(p: ChannelEditorParams) -> list[tuple[str, str]]:
    """Block face: per output the channels it gets ("out1: 1-8", "out2: Ref, 5, ch1-ch2")."""
    out = []
    for gi, text in enumerate(group_texts(p.groups), start=1):
        labels = []
        for piece in split_top(text, ","):
            if not piece:
                continue
            try:
                item = parse_item(piece)
            except ValueError:
                labels.append(piece + " (?)")
                continue
            if item.virtual or item.name:
                labels.append(item.name or item.text)
            elif item.ids is None:
                labels.append("all channels")
            else:
                labels.append(ids_text(item.ids))
        text = ", ".join(labels)
        out.append((f"out{gi}", text if len(text) <= 32 else text[:31] + "…"))
    if p.rest:
        out.append((f"out{len(out) + 1}", "the rest"))
    return out


def ids_text(ids: list) -> str:
    """[1, 2, 3, 4, 9, 7] -> "1-4, 9, 7" (keeps the order; ascending runs of 3+ become ranges)."""
    def is_int(c):
        return isinstance(c, (int, np.integer)) and not isinstance(c, bool)
    parts, i = [], 0
    while i < len(ids):
        j = i
        while is_int(ids[i]) and j + 1 < len(ids) and is_int(ids[j + 1]) and ids[j + 1] == ids[j] + 1:
            j += 1
        if j - i >= 2:
            parts.append(f"{ids[i]}-{ids[j]}")
        else:
            parts.extend(str(c) for c in ids[i:j + 1])
        i = j + 1
    return ", ".join(parts)


def _computed(cols, in_file: bool) -> bool:
    """Whether an output's samples are made here (copied / computed) rather than passed on as part of the file."""
    return not in_file or any(c[0] == "virtual" for c in cols)


def memory(p: ChannelEditorParams, inputs) -> int:
    """Bytes needed: the outputs made here, plus one piece of the file while computing from it."""
    x = inputs.get("in")
    ids = list(x.channels)
    names = [str(x.channel_names[i]) if i < len(x.channel_names) else "" for i in range(len(ids))]
    try:
        outputs = plan(p, ids, names)
    except Exception:
        return 0
    in_file = isinstance(x.data, LazyArray)
    made = [cols for cols in outputs if _computed(cols, in_file)]
    total = sum(len(cols) for cols in made) * x.n_samples * 8
    if in_file and made and x.n_samples:
        a, b = x.data.blocks()[0]
        total += 2 * x.n_channels * (b - a) * 8
    return total


def _fill(out: np.ndarray, cols, src, lookup, where: str):
    """out[k] = column k of an output, from `src` (rows = the input's channels, any time span)."""
    for k, col in enumerate(cols):
        out[k] = src[col[1]] if col[0] == "real" else evaluate(col[1], src, lookup, where)


@processor(BLOCK_NAME, inputs={"in": SignalData}, outputs={"out1": SignalData},
           params=ChannelEditorParams, outputs_fn=_outputs, window=BLOCK_NAME,
           describe=describe, lazy=True, memory=memory)
def channel_editor(p: ChannelEditorParams, **inputs) -> dict:
    """Split channels into outputs: choose each output's channels, their order and names; add virtual
    channels (A - B, A + B, mean). Open the block (Edit…) to edit."""
    x: SignalData = inputs["in"]
    ids = list(x.channels)
    names_in = [str(x.channel_names[i]) if i < len(x.channel_names) else "" for i in range(len(ids))]
    outputs = plan(p, ids, names_in)
    if p.rest and not outputs[-1]:
        warn("Channel editor: every channel is in an output, the rest output has no channels")

    rename = _parse_rename(p.rename)
    id_texts = {str(c) for c in ids}
    unknown = [k for k in rename if k not in id_texts]
    if unknown:
        raise ValueError(f"Channel editor: rename refers to unknown channel ids: {', '.join(unknown)}")
    any_named = any(c[0] == "virtual" or c[2] for cols in outputs for c in cols)
    has_names = bool(x.channel_names) or bool(rename) or p.renumber or any_named
    bad = set(x.bad_channels)
    ints = [c for c in ids if isinstance(c, (int, np.integer)) and not isinstance(c, bool)]
    next_id = (int(max(ints)) if ints else len(ids)) + 1
    lookup = Lookup(ids, names_in)
    float_dtype = x.data.dtype if x.data.dtype.kind == "f" else np.dtype(np.float32)
    in_file = isinstance(x.data, LazyArray)
    pieces = x.data.blocks() if in_file and any(_computed(cols, True) for cols in outputs) else []
    made = {}
    for gi, cols in enumerate(outputs, start=1):
        virtual = any(c[0] == "virtual" for c in cols)
        if not _computed(cols, in_file):
            made[gi] = x.data.view(rows=[c[1] for c in cols])
            continue
        data = np.empty((len(cols), x.n_samples), dtype=float_dtype if virtual else x.data.dtype)
        if not in_file:
            _fill(data, cols, x.data, lookup, f"Channel editor, output {gi}")
        made[gi] = data
    for i, (a, b) in enumerate(pieces):   # outputs computed from a recording still in its file
        chunk = x.data[:, a:b]
        for gi, cols in enumerate(outputs, start=1):
            if isinstance(made[gi], np.ndarray):
                _fill(made[gi][:, a:b], cols, chunk, lookup, f"Channel editor, output {gi}")
        progress(i + 1, len(pieces))

    out, kept = {}, set()
    for port, (gi, cols) in zip(_port_names(p), enumerate(outputs, start=1)):
        data = made[gi]
        new_ids, names, bad_out, listed = [], [], [], []
        moved = []   # (input channel id, its id in this output): electrode facts follow real channels only
        made_units = {}   # a made channel (A - B, a mean) in the unit of its first channel, where not x.unit
        for k, col in enumerate(cols):
            if col[0] == "real":
                r = col[1]
                c = ids[r]
                new_id = k + 1 if p.renumber else c
                name = col[2] or rename.get(str(c), names_in[r])
                if not name and p.renumber:
                    name = str(c)  # keep the original id visible after renumbering
                is_bad = c in bad
                listed.append(c)
                moved.append((c, new_id))
            else:
                item, rows = col[1], col[2]
                if p.renumber:
                    new_id = k + 1
                else:
                    new_id, next_id = next_id, next_id + 1
                name = item.name or item.text
                is_bad = any(ids[r] in bad for r in rows)
                listed.append(name)
                if rows and x.unit_of(ids[rows[0]]) != x.unit:
                    made_units[str(new_id)] = x.unit_of(ids[rows[0]])
            new_ids.append(new_id)
            names.append(name)
            if is_bad:
                bad_out.append(new_id)
        step = {"op": BLOCK_NAME, "output": port, "channels": listed, **to_dict(p)}
        kept.update(old for old, _ in moved)
        out[port] = x.derive(data, step, channels=new_ids, channel_names=names if has_names else [],
                             electrodes=x.renumber_electrodes(moved), events=x.events.renumbered(moved)[0],
                             channel_units={**x.renumber_units(moved), **made_units},
                             bad_channels=list(dict.fromkeys(bad_out)),
                             bad_intervals=[list(iv) for iv in x.bad_intervals])
    lost = x.events.renumbered([(c, c) for c in kept])[1]
    if lost:
        warn(f"Channel editor: {lost} event(s) of channels in no output were left out")
    return out


_id_range_text = id_range_text
