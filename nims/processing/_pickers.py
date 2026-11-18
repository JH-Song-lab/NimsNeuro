"""Option lists for picked parameters (Qt-free; see nims.framework.core.params.Pick).

Each helper returns an `options(inputs, params)` function that lists what the block's inputs actually
contain, so the editor window can offer drop-downs / check lists instead of typed text:

    channel_options("in")            channels of a signal / epochs ("3", "3 (EOG)", bad ones marked)
    label_options("events", "in")    event labels of the first connected port among those given
                                     (Events, Epochs: their labels; a signal: its stored events)

Ready-made Pick specs for the common cases are below (LABELS_ALL(...), ...).
"""
from __future__ import annotations

import re
from collections import Counter

from nims.framework.core.params import Pick


def natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]


def channel_options(port: str = "in"):
    def options(inputs: dict, p) -> list[tuple[str, str]]:
        x = inputs.get(port)
        if x is None or not hasattr(x, "channels"):
            return []
        bad = {str(c) for c in getattr(x, "bad_channels", [])}
        out = []
        for i, c in enumerate(x.channels):
            text = x.channel_label(i) if hasattr(x, "channel_label") else str(c)
            out.append((str(c), text + ("  — bad" if str(c) in bad else "")))
        return out
    return options


def labels_of(x, default: str = "") -> list[str] | None:
    """Event labels carried by a data object (None when it carries none)."""
    from nims.framework.datatype import EpochedData, EventData, SignalData
    if isinstance(x, EventData):
        labels = list(x.labels)
    elif isinstance(x, EpochedData):
        labels = [str(s) for s in x.epoch_labels]
    elif isinstance(x, SignalData):
        n = len(getattr(x, "event_times", []))
        labels = [str(s) for s in list(x.event_labels)[:n]]
        labels += [""] * (n - len(labels))
    else:
        return None
    return [s or default for s in labels]


def counted(labels: list[str]) -> list[tuple[str, str]]:
    counts = Counter(labels)
    return [(s, f"{s}  ({n})") for s, n in sorted(counts.items(), key=lambda kv: natural_key(kv[0])) if s]


def label_options(*ports: str, default=None):
    """Labels of the first connected port among `ports`; `default(params)` names unlabeled events."""
    def options(inputs: dict, p) -> list[tuple[str, str]]:
        for port in ports or ("in",):
            x = inputs.get(port)
            if x is None:
                continue
            labels = labels_of(x, default(p) if default else "")
            if labels is not None:
                return counted(labels)
        return []
    return options


def labels_pick(*ports: str, default=None) -> Pick:
    """Check list of event labels; nothing chosen = every label."""
    return Pick("many", label_options(*ports, default=default), empty="all", all_toggle=True)


def channel_pick(port: str = "in", empty: str = "(choose)") -> Pick:
    return Pick("one", channel_options(port), empty=empty)
