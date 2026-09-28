"""Helpers shared by the writers: the NIMS metadata that rides along in foreign formats."""
from __future__ import annotations

import json

from nims.data import DataObject, to_jsonable

META_KEY = "nims_meta"  # name used for the JSON metadata in every format that has room for it


def nims_meta(obj: DataObject) -> dict:
    """Everything needed to rebuild `obj` besides its arrays (kind, channels, history, ...)."""
    return to_jsonable(dict(obj._meta(), kind=obj.kind), max_items=100000)


def meta_json(obj: DataObject, **extra) -> str:
    return json.dumps(dict(nims_meta(obj), **extra))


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
