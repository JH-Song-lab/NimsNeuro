"""Helpers shared by the readers."""
from __future__ import annotations

import math
import os

MISSING_TEXT = {"", "none", "nan", "n/a"}


def source_info(path: str, fmt: str) -> dict:
    return {"format": fmt, "path": os.path.abspath(path), "name": os.path.basename(os.path.normpath(path))}


def electrodes_from(ids: list, **columns) -> dict:
    """SignalData.electrodes from per-channel columns (lists in channel order; nims/framework/datatype/channel_data.py):
    electrodes_from(ids, x=[...], y=[...], frame="probe", impedance=[...]). A scalar is the same for every channel
    that has something else; missing values (None, NaN, "") are left out, and so are channels with nothing."""
    out = {}
    for i, cid in enumerate(ids):
        entry = {}
        for key, col in columns.items():
            if col is None or isinstance(col, str):
                continue
            v = col[i] if i < len(col) else None
            if hasattr(v, "item"):
                v = v.item()
            if isinstance(v, bytes):
                v = v.decode("utf-8", "replace")
            if v is None or (isinstance(v, float) and not math.isfinite(v)):
                continue
            if isinstance(v, str):
                v = v.strip()
                if v.lower() in MISSING_TEXT:
                    continue
            entry[key] = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v
        if not entry:
            continue
        for key, col in columns.items():   # scalars (e.g. frame) only where there is something
            if isinstance(col, str):
                entry[key] = col
        out[str(cid)] = entry
    return out
