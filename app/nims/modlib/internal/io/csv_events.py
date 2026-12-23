"""Events next to a CSV recording: "<name>.events.csv" with the columns time, label, duration, kind, channel
(duration in s, 0 = a point event; channel = the channel id, empty = a common event). The CSV writer writes it,
the CSV reader reads it back; a file with only the first two columns (time, label) is read too."""
from __future__ import annotations

import csv
import os

import numpy as np

from nims.api import EventData
from nims.modlib.internal.io.writer_meta import channel_from_text, channel_text

EVENTS_SUFFIX = ".events.csv"
EVENTS_HEADER = ["time", "label", "duration", "kind", "channel"]


def events_path(path: str) -> str:
    return os.path.splitext(path)[0] + EVENTS_SUFFIX


def write_events_sidecar(ev: EventData, path: str):
    with open(events_path(path), "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(EVENTS_HEADER)
        w.writerows([repr(float(t)), s, repr(float(d)) if d else "0", k, channel_text(c)]
                    for t, s, d, k, c in zip(ev.times, ev.labels, ev.durations, ev.kinds, ev.event_channels))


def read_events_sidecar(path: str, channel_ids=()) -> EventData | None:
    """The events of "<name>.events.csv" next to `path` (None when there is no such NIMS sidecar). Channel texts
    become the signal's own ids (`channel_ids`) when one matches."""
    ev = events_path(path)
    if not os.path.isfile(ev):
        return None
    times, labels, durations, kinds, channels = [], [], [], [], []
    try:
        with open(ev, encoding="utf-8-sig", newline="") as fh:
            rows = csv.reader(fh)
            head = [c.strip().lower() for c in next(rows, [])]
            if head[:2] != EVENTS_HEADER[:2]:
                return None
            col = {name: head.index(name) for name in EVENTS_HEADER[2:] if name in head}
            for row in rows:
                if not row or not row[0].strip():
                    continue
                cell = lambda name: row[col[name]] if name in col and col[name] < len(row) else ""  # noqa: E731
                times.append(float(row[0]))
                labels.append(row[1] if len(row) > 1 else "")
                durations.append(float(cell("duration") or 0.0))
                kinds.append(cell("kind"))
                channels.append(channel_from_text(cell("channel"), channel_ids))
    except (OSError, ValueError, csv.Error, UnicodeDecodeError):
        return None
    return EventData(times, labels=labels, durations=durations, kinds=kinds, channels=channels)
