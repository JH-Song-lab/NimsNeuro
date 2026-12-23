"""Block: Events — make event times (stimuli, triggers, marks) for epoching.

Sources
  * Manual:     typed times, separated by "," ";" or new lines, each "t" or "t:label":
                  "1.5, 3.2, 10:stim, 12.5:tone"
  * Periodic:   one event every `interval` s from `start` until `end` (0 = end of the input data).
  * Threshold:  crossings of a trigger / TTL channel of the input (`channel`, `threshold`, `edge`);
                threshold "auto" = halfway between the channel's 1st and 99th percentile.
                Crossings closer than `min gap` to the previous event are ignored.
  * File:       CSV / TXT / TSV with the time (s) in the first column and an optional label in the
                second; lines whose first field is not a number (headers) are skipped.
  * From recording: the events stored in the recording itself (SignalData.events:
                EDF+/FIF/BrainVision annotations, NWB trials / annotations, Intan digital inputs and
                stimulation, …), with their durations, kinds and channels. `Only labels` keeps some of them
                ("DIN1, stim"; empty = all).

Manual, Periodic and File times are seconds from the start of the input data (like the Time editor
block) when "Relative to data start" is on and a signal is connected; otherwise they are
absolute seconds. The output always holds absolute times (same clock as SignalData.time()).
Events without a ":label" get the `label` parameter.

The input is optional: Manual and File events need no signal (they are then absolute).
Note: the File source is re-read when its parameters change; after editing the file itself, change a
parameter (or re-add the block) to reload it.

Editing: the block face shows only the settings of the chosen source. Double-click the block (or click a
▾ value) for the editor window: the trigger channel is picked from the input's channels, the stored
labels from those present in the recording, manual times are entered in a small table and the file
with Browse….
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

import numpy as np

from nims.api import EventData, Pick, SignalData, channel_pick, labels_pick, param, processor, to_dict, warn
from nims.modlib.internal.channels.channel_expr import Lookup

BLOCK_NAME = "Events"
SOURCES = ["Manual", "Periodic", "Threshold", "File", "From recording"]
EDGES = ["rising", "falling", "both"]
MAX_EVENTS = 1_000_000


def _src(*names):
    return lambda p: p.source in names


def _n_times(text: str) -> str:
    n = len([s for s in _SEP.split(str(text or "")) if s.strip()])
    return "add times" if not n else f"{n} time{'s' if n != 1 else ''}"


@dataclass
class EventsParams:
    source: str = param("Manual", label="Source", choices=SOURCES)
    times: str = param("", label="Times (s)", help="Manual: event times in seconds, each with an optional label",
                       show=_src("Manual"), pick=Pick("times", display=_n_times))
    interval: float = param(1.0, label="Interval (s)", min=0.0, decimals=4, help="Periodic: time between events",
                            show=_src("Periodic"))
    start: float = param(0.0, label="Start (s)", min=0.0, decimals=4, help="Periodic: time of the first event",
                         show=_src("Periodic"))
    end: float = param(0.0, label="End (s)", min=0.0, decimals=4, help="Periodic: last time (0 = end of data)",
                       show=_src("Periodic"))
    channel: str = param("", label="Channel", help="Threshold: the trigger / TTL channel of the input",
                         show=_src("Threshold"), pick=channel_pick("in"))
    threshold: str = param("auto", label="Threshold",
                           help='Threshold: level in the channel\'s units, or "auto" (halfway between '
                                'the 1st and 99th percentile)', show=_src("Threshold"), pick=Pick("auto_number"))
    edge: str = param("rising", label="Edge", choices=EDGES, help="Threshold: which crossings are events",
                      show=_src("Threshold"))
    min_gap: float = param(0.0, label="Min gap (s)", min=0.0, decimals=4,
                           help="Threshold: ignore crossings closer than this to the previous event",
                           show=_src("Threshold"))
    path: str = param("", label="File", help="File: CSV / TXT with time (s) in column 1, label in column 2",
                      show=_src("File"), pick=Pick("file", empty="Browse…",
                                                   filter="Event files (*.csv *.txt *.tsv);;All files (*)"))
    only: str = param("", label="Only labels",
                      help="From recording: keep only events with these labels (nothing chosen = all)",
                      show=_src("From recording"),
                      pick=labels_pick("in", default=lambda p: p.label.strip() or "event"))
    label: str = param("event", label="Label", recording=False, help="Label of events that have none",
                       show=_src("Manual", "Periodic", "Threshold", "File"))
    relative: bool = param(True, label="Relative to data start",
                           help="Manual / Periodic / File: seconds from the start of the input data "
                                "(off, or no input: absolute seconds)", show=_src("Manual", "Periodic", "File"))


_SEP = re.compile(r"[,;\n]+")


def parse_manual(text: str, default_label: str) -> tuple[list[float], list[str]]:
    """ "1.5, 10:stim" -> ([1.5, 10.0], [default, "stim"]). Raises ValueError on a bad entry."""
    times, labels = [], []
    for piece in _SEP.split(text or ""):
        piece = piece.strip()
        if not piece:
            continue
        t, _, lab = piece.partition(":")
        try:
            times.append(float(t.strip().rstrip("s")))
        except ValueError:
            raise ValueError(f'Events: cannot read "{piece}". Use seconds with an optional label, '
                             f'e.g. "1.5, 10:stim".') from None
        labels.append(lab.strip() or default_label)
    return times, labels


def read_event_file(path: str, default_label: str) -> tuple[list[float], list[str]]:
    if not path:
        raise ValueError("Events: choose an event file (File source).")
    if not os.path.isfile(path):
        raise ValueError(f"Events: file not found: {path}")
    times, labels = [], []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            fields = [s.strip().strip('"') for s in re.split(r"[,;\t]|\s{2,}", line.strip())]
            if len(fields) == 1:
                fields = line.split()
            if not fields or not fields[0]:
                continue
            try:
                t = float(fields[0])
            except ValueError:
                continue  # header / comment
            times.append(t)
            labels.append(fields[1] if len(fields) > 1 and fields[1] else default_label)
    if not times:
        raise ValueError(f"Events: no event times found in {os.path.basename(path)} "
                         f"(expected a number in the first column).")
    return times, labels


def _threshold_events(p: EventsParams, x: SignalData) -> list[float]:
    if not p.channel.strip():
        raise ValueError("Events: choose the trigger channel (Threshold source).")
    names = [str(n) for n in x.channel_names] if x.channel_names else []
    row = Lookup(list(x.channels), names).row(p.channel.strip(), "Events: ")
    y = np.asarray(x.data[row], dtype=np.float64)
    bad = ~np.isfinite(y)
    if bad.any():   # a sample that is not a number keeps the level before it: no made-up edge, no lost one
        if bad.all():
            raise ValueError(f"Events: channel {p.channel} has no numbers (NaN / inf only).")
        idx = np.where(bad, 0, np.arange(len(y)))
        np.maximum.accumulate(idx, out=idx)
        first = int(np.argmax(~bad))
        y = y[idx]
        y[:first] = y[first]
    if p.threshold.strip().lower() in ("", "auto"):
        lo, hi = np.percentile(y, [1, 99]) if y.size else (0.0, 0.0)
        if hi <= lo:
            raise ValueError(f"Events: channel {p.channel} is flat; no threshold can be found automatically.")
        level = (lo + hi) / 2
    else:
        try:
            level = float(p.threshold)
        except ValueError:
            raise ValueError(f'Events: threshold "{p.threshold}" is not a number or "auto".') from None
    above = y > level
    change = np.flatnonzero(np.diff(above.astype(np.int8)))
    rising = above[change + 1]
    if p.edge == "rising":
        idx = change[rising] + 1
    elif p.edge == "falling":
        idx = change[~rising] + 1
    else:
        idx = change + 1
    times = x.t0 + idx / x.fs
    if p.min_gap > 0 and len(times):
        keep, last = [], -np.inf
        for t in times:
            if t - last >= p.min_gap:
                keep.append(t)
                last = t
        times = np.asarray(keep)
    return list(times)


def _recording_events(p: EventsParams, x: SignalData | None) -> EventData:
    """The recording's events (all five facts), empty labels filled with `label`, only the wanted labels."""
    if x is None:
        raise ValueError("Events: connect the recording whose stored events you want (From recording source).")
    ev = x.events
    times, labels = ev.times, list(ev.labels)
    if not len(times):
        raise ValueError("Events: this recording has no stored events (From recording source). Use another "
                         "source, e.g. Threshold on a trigger channel.")
    default = p.label.strip() or "event"
    labels = [s or default for s in labels]
    wanted = [s.strip() for s in str(p.only or "").replace(";", ",").split(",") if s.strip()]
    keep = list(range(len(times)))
    if wanted:
        keep = [i for i, s in enumerate(labels) if s in set(wanted)]
        if not keep:
            names = sorted(set(labels))
            listed = ", ".join(names[:30]) + (" …" if len(names) > 30 else "")
            raise ValueError(f'Events: no stored events with labels "{p.only}". Labels in the recording: {listed}')
    part = ev.take(np.asarray(keep, int))
    return EventData(part.times, labels=[labels[i] for i in keep], durations=part.durations, kinds=part.kinds,
                     channels=part.event_channels)


def memory(p: EventsParams, inputs) -> int:
    """Bytes needed: the trigger channel in float64 for a threshold, else nothing to speak of."""
    x = inputs.get("in")
    return 24 * x.n_samples if (x is not None and p.source == "Threshold") else 0


@processor(BLOCK_NAME, inputs={"in?": SignalData}, outputs={"out": EventData},
           params=EventsParams, window="Settings form", memory=memory,
           lazy=True)   # reads the trigger channel only
def events(p: EventsParams, **inputs) -> EventData:
    """Event times for epoching: typed, periodic, from a trigger channel, from a CSV/TXT file, or the
    events stored in the recording (file annotations, digital inputs, …)."""
    x: SignalData | None = inputs.get("in")
    recorded = None  # From recording: the stored events, with their durations, kinds and channels
    offset = x.t0 if (x is not None and p.relative) else 0.0
    label = p.label.strip() or "event"
    if p.source == "Manual":
        times, labels = parse_manual(p.times, label)
        times = [t + offset for t in times]
    elif p.source == "File":
        times, labels = read_event_file(p.path, label)
        times = [t + offset for t in times]
    elif p.source == "Periodic":
        if p.interval <= 0:
            raise ValueError("Events: the interval must be > 0 (Periodic source).")
        if p.end > 0:
            stop = p.end + offset
        elif x is not None:
            stop = x.t0 + x.duration
        else:
            raise ValueError("Events: connect a signal or set End (Periodic source).")
        first = p.start + offset
        n = int(np.floor((stop - first) / p.interval + 1e-9)) + 1 if stop >= first else 0
        if n > MAX_EVENTS:
            raise ValueError(f"Events: {n} events is too many; use a longer interval.")
        times = list(first + np.arange(max(n, 0)) * p.interval)
        if times and p.end <= 0 and x is not None and times[-1] >= stop:
            times = times[:-1]  # an event exactly at the end of the data has no samples after it
        labels = [label] * len(times)
    elif p.source == "Threshold":
        if x is None:
            raise ValueError("Events: connect the signal with the trigger channel (Threshold source).")
        times = _threshold_events(p, x)
        labels = [label] * len(times)
    elif p.source == "From recording":
        recorded = _recording_events(p, x)
        times, labels = list(recorded.times), recorded.labels
    else:
        raise ValueError(f"Events: unknown source {p.source!r} (use one of {', '.join(SOURCES)}).")
    if not times:
        warn("Events: no events")
    elif x is not None:
        t_a, t_b = x.t0, x.t0 + x.duration
        outside = sum(1 for t in times if t < t_a or t > t_b)
        if outside:
            warn(f"Events: {outside} event(s) outside the data ({t_a:g}-{t_b:g} s)")
    source = {"name": BLOCK_NAME, **({"path": p.path} if p.source == "File" else {})}
    step = {"op": BLOCK_NAME, **to_dict(p)}
    history = (list(x.history) if x is not None else []) + [step]
    if recorded is not None:
        return EventData(recorded.times, labels=labels, durations=recorded.durations, kinds=recorded.kinds,
                         channels=recorded.event_channels, source=source, history=history)
    return EventData(times=np.asarray(times, dtype=np.float64), labels=labels, source=source, history=history)
