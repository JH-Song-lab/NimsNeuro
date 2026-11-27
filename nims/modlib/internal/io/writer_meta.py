"""Helpers shared by the writers: the NIMS metadata that rides along in foreign formats, and the
recording events (SignalData.events) prepared for writing."""
from __future__ import annotations

import json

import numpy as np

from nims.api import DataObject, EventData, SignalData, warn

META_KEY = "nims_meta"  # name used for the JSON metadata in every format that has room for it
EVENT_META = SignalData.exact_meta  # the event name tables in a signal's metadata


def all_int_ids(ids) -> bool:
    """All channel ids are integers (not bools), so a format can store them as numbers."""
    return all(isinstance(c, (int, np.integer)) and not isinstance(c, (bool, np.bool_)) for c in ids)


def nims_meta(obj: DataObject, drop=()) -> dict:
    """Everything needed to rebuild `obj` besides its arrays (kind, channels, history, ...).
    `drop`: meta keys left out (e.g. EVENT_META when the format stores the events itself)."""
    return {k: v for k, v in obj.saved_meta().items() if k not in drop}


def meta_json(obj: DataObject, drop=(), **extra) -> str:
    return json.dumps(dict(nims_meta(obj, drop), **extra))


def recording_events(obj, fmt: str) -> EventData:
    """The events stored in `obj` (absolute s, sorted by time; ties keep their order), all five facts.

    NaN/inf times (and durations) are left out with a warning. Objects without events (e.g. spikes) give none."""
    ev = getattr(obj, "events", None)
    if ev is None or not ev.n_events:
        return EventData()
    ok = np.isfinite(ev.times) & np.isfinite(ev.durations)
    if not ok.all():
        warn(f"{fmt}: {int((~ok).sum())} event(s) with a NaN/inf time were not stored.")
        ev = ev.take(ok)
    return ev


def channel_text(c) -> str:
    """A channel id as text for formats that store text ("" = a common event)."""
    return "" if c is None else str(c)


def channel_from_text(text, ids) -> object:
    """The channel id written as `text` (None for "" = common): the signal's own id when one matches (so 5 and
    "5" come back as they were), else the text itself."""
    text = "" if text is None else str(text).strip()
    if not text:
        return None
    return next((c for c in ids if str(c) == text), text)


def not_bad(label: str, fmt: str, renamed: list) -> str:
    """Labels starting with "BAD" mark bad segments in EDF+/FIF readers (MNE, NIMS): prefix them with
    "event " so the event stays an event; `renamed` collects the originals for one warning."""
    if label.lower().startswith("bad"):
        renamed.append(label)
        return "event " + label
    return label


def warn_renamed(renamed: list, fmt: str):
    if renamed:
        shown = ", ".join(f'"{s}"' for s in sorted(set(renamed))[:5]) + (" …" if len(set(renamed)) > 5 else "")
        warn(f'{fmt}: {len(renamed)} event label(s) starting with "BAD" ({shown}) were saved as "event …", '
             f"because readers treat BAD annotations as bad segments.")


def unique_names(obj, fallback: str = "ch{}") -> list[str]:
    """Per-channel display names that are unique and non-empty (formats that key channels by name)."""
    names = []
    for i, cid in enumerate(obj.channels):
        n = str(obj.channel_names[i]) if i < len(obj.channel_names) and obj.channel_names[i] else ""
        names.append(n or fallback.format(cid))
    if len(set(names)) != len(names):
        names = [f"{fallback.format(cid)} {n}".strip() if n != fallback.format(cid) else n
                 for cid, n in zip(obj.channels, names)]
    if len(set(names)) != len(names):
        names = [f"{i + 1}:{n}" for i, n in enumerate(names)]
    return names
