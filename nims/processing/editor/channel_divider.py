"""Block: Channel divider — split the channels into groups, one output port per group.

Groups are typed as ordered channel id lists separated by ";":

    "1-8; 9-16; 20,18,19"   → out1 = ids 1..8, out2 = ids 9..16, out3 = ids 20, 18, 19 (in that order)
    "all"                   → out1 = every channel (default)

Each group keeps the order it is written in, so a single group also reorders channels. The same
channel may appear in several groups (it is copied). Outputs nobody connects to are simply dropped,
so leaving a group unconnected removes those channels from the pipeline.

  * rename:   "1=Ref, 2=CA1a" sets channel names by *input* channel id (applied in every output).
  * renumber: ids become 1..n inside each output; a channel without a name is then named after its
              original id, so channel_label() shows e.g. "1 (20)".
  * rest:     adds a last output with every channel not listed in any group (input order).

Bad channel marks follow their channel (renumbered with it); bad time intervals are kept as they are.
The number of output ports only depends on the number of ";"-separated groups (+1 for rest), so the
ports stay stable while a group is still being typed.
"""
from __future__ import annotations

from dataclasses import dataclass

from nims.core.params import param, parse_id_list, to_dict
from nims.core.registry import processor
from nims.core.warnings import warn
from nims.data import SignalData


@dataclass
class ChannelDividerParams:
    groups: str = param("all", label="Groups",
                        help='Channel id groups separated by ";", e.g. "1-8; 9-16; 20,18,19". '
                             'One output per group, in the written order.')
    rename: str = param("", label="Rename", help='Channel names by input id, e.g. "1=Ref, 2=CA1a"')
    renumber: bool = param(False, label="Renumber 1..n", help="Renumber channel ids 1..n in each output")
    rest: bool = param(False, label="Rest output", help="Add a last output with every channel not in a group")


def _group_texts(text: str) -> list[str]:
    """The ";"-separated group texts (empty text = one group with all channels). Never raises."""
    parts = [s.strip() for s in str(text or "").split(";")]
    parts = [s for s in parts if s]
    return parts or ["all"]


def _port_names(p: ChannelDividerParams) -> list[str]:
    n = len(_group_texts(p.groups)) + (1 if p.rest else 0)
    return [f"out{i + 1}" for i in range(n)]


def _outputs(p: ChannelDividerParams) -> dict:
    try:
        names = _port_names(p)
    except Exception:  # called while the user types: never raise here
        names = ["out1"]
    return {n: SignalData for n in names}


def _parse_group(text: str, index: int) -> list[int] | None:
    try:
        return parse_id_list(text)
    except ValueError:
        raise ValueError(f'Channel divider: cannot read group {index} "{text}". '
                         f'Use channel ids like "1-8" or "20,18,19".') from None


def _parse_rename(text: str) -> dict[str, str]:
    """ "1=Ref, 2=CA1a" -> {"1": "Ref", "2": "CA1a"} (keys are id text)."""
    out: dict[str, str] = {}
    for item in str(text or "").replace(";", ",").split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f'Channel divider: cannot read rename entry "{item}". Use "id=name", e.g. "1=Ref".')
        key, name = (s.strip() for s in item.split("=", 1))
        if not key:
            raise ValueError(f'Channel divider: rename entry "{item}" has no channel id.')
        out[key] = name
    return out


@processor("Channel divider", inputs={"in": SignalData}, outputs={"out1": SignalData},
           params=ChannelDividerParams, category="Data Editor", outputs_fn=_outputs)
def channel_divider(p: ChannelDividerParams, **inputs) -> dict:
    """Split channels into ordered groups (one output each); rename / renumber channels."""
    x: SignalData = inputs["in"]
    ids = list(x.channels)
    index = {c: i for i, c in enumerate(ids)}
    by_text = {str(c): c for c in ids}  # ids typed as text (also matches non-int ids)

    groups: list[list] = []
    for gi, text in enumerate(_group_texts(p.groups), start=1):
        parsed = _parse_group(text, gi)
        group = list(ids) if parsed is None else [by_text.get(str(c), c) for c in parsed]
        missing = [c for c in group if c not in index]
        if missing:
            raise ValueError(f"Channel divider: unknown channel ids in group {gi}: {missing}. "
                             f"Available: {_id_range_text(ids)}")
        dup = sorted({c for c in group if group.count(c) > 1}, key=group.index)
        if dup and not p.renumber:
            raise ValueError(f"Channel divider: channel ids {dup} appear twice in group {gi}. "
                             f"Remove the duplicates or turn on renumbering.")
        groups.append(group)
    if p.rest:
        listed = {c for g in groups for c in g}
        rest = [c for c in ids if c not in listed]
        if not rest:
            warn("Channel divider: every channel is in a group, the rest output has no channels")
        groups.append(rest)

    rename = _parse_rename(p.rename)
    unknown = [k for k in rename if k not in by_text]
    if unknown:
        raise ValueError(f"Channel divider: rename refers to unknown channel ids: {', '.join(unknown)}")
    names_in = [str(x.channel_names[i]) if i < len(x.channel_names) else "" for i in range(len(ids))]
    has_names = bool(x.channel_names) or bool(rename) or p.renumber
    bad = set(x.bad_channels)

    out = {}
    for port, group in zip(_port_names(p), groups):
        rows = [index[c] for c in group]
        new_ids = list(range(1, len(group) + 1)) if p.renumber else list(group)
        names = []
        if has_names:
            for c, r in zip(group, rows):
                name = rename.get(str(c), names_in[r])
                if not name and p.renumber:
                    name = str(c)  # keep the original id visible after renumbering
                names.append(name)
        bad_out = [n for c, n in zip(group, new_ids) if c in bad]
        step = {"op": "Channel divider", "output": port, "channels": list(group), **to_dict(p)}
        out[port] = x.derive(x.data[rows], step, channels=new_ids, channel_names=names,
                             bad_channels=list(dict.fromkeys(bad_out)),
                             bad_intervals=[list(iv) for iv in x.bad_intervals])
    return out


def _id_range_text(ids: list) -> str:
    if len(ids) > 12:
        return f"{ids[0]} … {ids[-1]} ({len(ids)} channels)"
    return ", ".join(map(str, ids))
