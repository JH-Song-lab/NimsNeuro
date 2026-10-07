"""Helpers shared by the writers: the NIMS metadata that rides along in foreign formats, and the
recording events (SignalData.event_times / event_labels) prepared for writing."""
from __future__ import annotations

import json

import numpy as np

from nims.core.warnings import warn
from nims.data import DataObject, to_jsonable

META_KEY = "nims_meta"  # name used for the JSON metadata in every format that has room for it


def nims_meta(obj: DataObject, drop=()) -> dict:
    """Everything needed to rebuild `obj` besides its arrays (kind, channels, history, ...).
    `drop`: meta keys left out (e.g. "event_labels" when the format stores the events itself)."""
    meta = {k: v for k, v in obj._meta().items() if k not in drop}
    out = to_jsonable(dict(meta, kind=obj.kind), max_items=100000)
    if "event_labels" in out:  # never truncated to "<list len=…>": it must match event_times
        out["event_labels"] = [str(s) for s in meta["event_labels"]]
    return out


def meta_json(obj: DataObject, drop=(), **extra) -> str:
    return json.dumps(dict(nims_meta(obj, drop), **extra))


def recording_events(obj, fmt: str) -> tuple[np.ndarray, list[str]]:
    """(times, labels) of the events stored in `obj` (absolute s), sorted by time (ties keep their order).

    Labels are padded with "" / cut to the number of times; NaN/inf times are left out with a warning.
    Objects without events (or without the fields, e.g. spikes) give empty results."""
    raw = getattr(obj, "event_times", None)
    times = np.asarray(np.zeros(0) if raw is None else raw, dtype=np.float64).ravel()
    if not times.size:
        return np.zeros(0), []
    labels = ["" if s is None else str(s) for s in list(getattr(obj, "event_labels", None) or [])]
    labels = (labels + [""] * len(times))[:len(times)]
    ok = np.isfinite(times)
    if not ok.all():
        warn(f"{fmt}: {int((~ok).sum())} event(s) with a NaN/inf time were not stored.")
    idx = np.flatnonzero(ok)
    idx = idx[np.argsort(times[idx], kind="stable")]
    return times[idx], [labels[i] for i in idx]


def events_outside(obj, times: np.ndarray) -> int:
    """How many event times lie outside the data ([t0, t0 + duration])."""
    if not len(times):
        return 0
    a = float(getattr(obj, "t0", 0.0))
    b = a + float(getattr(obj, "duration", 0.0))
    return int(np.sum((times < a) | (times > b)))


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
