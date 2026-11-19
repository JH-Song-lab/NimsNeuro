"""Events next to a CSV recording: "<name>.events.csv" with the columns time, label. The CSV writer writes it,
the CSV reader reads it back."""
from __future__ import annotations

import csv
import os

import numpy as np

EVENTS_SUFFIX = ".events.csv"
EVENTS_HEADER = ["time", "label"]


def events_path(path: str) -> str:
    return os.path.splitext(path)[0] + EVENTS_SUFFIX


def read_events_sidecar(path: str) -> tuple[np.ndarray, list[str]] | None:
    """(times, labels) from "<name>.events.csv" next to `path` (None when there is no such NIMS sidecar)."""
    ev = events_path(path)
    if not os.path.isfile(ev):
        return None
    times, labels = [], []
    try:
        with open(ev, encoding="utf-8-sig", newline="") as fh:
            rows = csv.reader(fh)
            if [c.strip().lower() for c in next(rows, [])][:2] != EVENTS_HEADER:
                return None
            for row in rows:
                if not row or not row[0].strip():
                    continue
                times.append(float(row[0]))
                labels.append(row[1] if len(row) > 1 else "")
    except (OSError, ValueError, csv.Error, UnicodeDecodeError):
        return None
    return np.asarray(times, np.float64), labels
