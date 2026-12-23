"""Events: time points or spans (stimuli, triggers, behaviour marks, key presses).

Each event has five facts:
  time      absolute seconds (same clock as SignalData.time()), float64
  duration  seconds, float64 (0 = a point event)
  kind      where in the file it came from: a marker / keyboard / TTL channel, a TDT store, an
            NWB series ... ("" when the file does not say)
  label     what it is: the key, the marker text, the code value ("" when none)
  channel   the channel id the event belongs to (a stimulation on channel 5, a spindle found on Fp1), or
            None for a common event that concerns every channel (a trigger, a key press, a trial)

Kinds, labels and channels repeat a lot (thousands of "Keyboard" events), so each one is kept once in a
table (`kind_names`, `label_names`, `channel_ids`) and every event holds only its number in that table
(`kind_codes`, `label_codes`, `channel_codes`; channel code -1 = common). `kinds` / `labels` / `event_channels`
give the values back, one per event.

An EventData is never changed in place: it is shared by every block a recording passes through.
`take`, `shifted`, `within`, `renumbered`, ... return a new one. Blocks that change time (Time editor,
Stitch) move and cut the events like bad intervals; blocks that change channel ids (Channel editor,
Stitch (channels)) renumber the channel events like bad channels; common events are never touched by those.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .base import DataObject, register_data_type, to_jsonable

COMMON = -1  # channel code of a common event


def _code_dtype(n_names: int):
    return np.uint8 if n_names <= 0xFF else np.uint16 if n_names <= 0xFFFF else np.int32


def _channel_dtype(n_ids: int):
    return np.int16 if n_ids < 0x7FFF else np.int32


def _id(c):
    """A channel id as a plain Python value (numpy integers / text become int / str)."""
    if isinstance(c, (bool, np.bool_)):
        return int(c)
    if isinstance(c, (np.integer,)):
        return int(c)
    if isinstance(c, np.str_):
        return str(c)
    return c


def encode(texts, n: int) -> tuple[np.ndarray, list[str]]:
    """(codes, names) of `texts` (one text per event; any other length gives n empty texts).
    Names are in order of first appearance."""
    texts = list(texts) if texts is not None else []
    if len(texts) != n:
        texts = [""] * n
    index: dict[str, int] = {}
    codes = np.empty(n, np.int64)
    for i, s in enumerate(texts):
        s = "" if s is None else str(s)
        codes[i] = index.setdefault(s, len(index))
    return codes.astype(_code_dtype(len(index))), list(index)


def encode_channels(channels, n: int) -> tuple[np.ndarray, list]:
    """(codes, ids) of `channels` (one channel id or None per event; any other length gives n common events)."""
    channels = list(channels) if channels is not None else []
    if len(channels) != n:
        return np.full(n, COMMON, np.int16), []
    index: dict = {}
    codes = np.empty(n, np.int64)
    for i, c in enumerate(channels):
        codes[i] = COMMON if c is None else index.setdefault(_id(c), len(index))
    return codes.astype(_channel_dtype(len(index))), list(index)


def _checked(codes, names, n: int, what: str, common: bool = False) -> tuple[np.ndarray, list]:
    names = [_id(s) for s in names] if common else [str(s) for s in names]
    codes = np.asarray(codes).ravel()
    if len(codes) != n:
        raise ValueError(f"EventData: {len(codes)} {what} codes for {n} events")
    low = COMMON if common else 0
    if n and (codes.min() < low or codes.max() >= len(names)):
        raise ValueError(f"EventData: a {what} code points outside its {len(names)} entries")
    dtype = _channel_dtype(len(names)) if common else _code_dtype(len(names))
    return codes.astype(dtype, copy=False), names


@register_data_type
@dataclass(init=False)
class EventData(DataObject):
    """times / durations: float64 seconds, sorted by time (ties keep their order).
    kind_codes / label_codes / channel_codes: number of each event's value in kind_names / label_names /
    channel_ids (channel code -1 = a common event)."""

    kind = "events"
    label = "Events"
    times: np.ndarray = field(default_factory=lambda: np.zeros(0))
    durations: np.ndarray = field(default_factory=lambda: np.zeros(0))
    kind_codes: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint8))
    kind_names: list = field(default_factory=list)
    label_codes: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint8))
    label_names: list = field(default_factory=list)
    channel_codes: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int16))
    channel_ids: list = field(default_factory=list)
    source: dict = field(default_factory=dict)
    history: list = field(default_factory=list)

    def __init__(self, times=(), labels=None, durations=None, kinds=None, channels=None, source=None,
                 history=None, *, label_codes=None, label_names=None, kind_codes=None, kind_names=None,
                 channel_codes=None, channel_ids=None):
        """Give the values (`labels`, `kinds`, `channels`: one per event) or their tables (`label_codes` +
        `label_names`, ...). Missing durations are 0, missing texts "", missing channels common."""
        t = np.asarray(times, dtype=np.float64).ravel()
        n = len(t)
        d = np.zeros(n) if durations is None else np.asarray(durations, dtype=np.float64).ravel()
        if len(d) != n:
            d = np.zeros(n)
        lc, ln = (_checked(label_codes, label_names or [], n, "label") if label_codes is not None
                  else encode(labels, n))
        kc, kn = (_checked(kind_codes, kind_names or [], n, "kind") if kind_codes is not None
                  else encode(kinds, n))
        cc, ci = (_checked(channel_codes, channel_ids or [], n, "channel", common=True)
                  if channel_codes is not None else encode_channels(channels, n))
        order = np.argsort(t, kind="stable")
        if n and np.any(order != np.arange(n)):
            t, d, lc, kc, cc = t[order], d[order], lc[order], kc[order], cc[order]
        self.times, self.durations = t, d
        self.label_codes, self.label_names = lc, ln
        self.kind_codes, self.kind_names = kc, kn
        self.channel_codes, self.channel_ids = cc, ci
        self.source = dict(source or {})
        self.history = list(history or [])

    # values, one per event (built once: every item is the same object as in the table) ---------------
    @property
    def labels(self) -> list[str]:
        if "_labels" not in self.__dict__:
            self.__dict__["_labels"] = [self.label_names[c] for c in self.label_codes.tolist()]
        return self.__dict__["_labels"]

    @property
    def kinds(self) -> list[str]:
        if "_kinds" not in self.__dict__:
            self.__dict__["_kinds"] = [self.kind_names[c] for c in self.kind_codes.tolist()]
        return self.__dict__["_kinds"]

    @property
    def event_channels(self) -> list:
        """Channel id of each event, None for a common event (not `channels`: on channel data that name means
        the data's channel ids)."""
        if "_channels" not in self.__dict__:
            ids = self.channel_ids
            self.__dict__["_channels"] = [None if c < 0 else ids[c] for c in self.channel_codes.tolist()]
        return self.__dict__["_channels"]

    def __getstate__(self):  # the value lists are rebuilt when needed, never sent to another process
        return {k: v for k, v in self.__dict__.items() if k not in ("_labels", "_kinds", "_channels")}

    @property
    def n_events(self) -> int:
        return len(self.times)

    @property
    def n_channel_events(self) -> int:
        """How many events belong to one channel (the others are common)."""
        return int(np.count_nonzero(self.channel_codes >= 0))

    def label_counts(self) -> dict[str, int]:
        return {self.label_names[c]: int(k) for c, k in
                sorted(Counter(self.label_codes.tolist()).items())}

    def kind_counts(self) -> dict[str, int]:
        return {self.kind_names[c]: int(k) for c, k in
                sorted(Counter(self.kind_codes.tolist()).items())}

    def select(self, labels=None, kinds=None) -> np.ndarray:
        """Indices of the events whose label is in `labels` and whose kind is in `kinds`
        (empty / None = any)."""
        keep = np.ones(self.n_events, bool)
        for wanted, codes, names in ((labels, self.label_codes, self.label_names),
                                     (kinds, self.kind_codes, self.kind_names)):
            if wanted:
                wanted = {str(s) for s in wanted}
                keep &= np.isin(codes, [i for i, s in enumerate(names) if s in wanted])
        return np.flatnonzero(keep)

    # new EventData from this one -------------------------------------------------------------------
    def _with(self, idx=None, **changes) -> "EventData":
        """A copy (of the events at `idx`, all when None) with some arrays / tables replaced."""
        sl = slice(None) if idx is None else idx
        kw = dict(times=self.times[sl], durations=self.durations[sl],
                  label_codes=self.label_codes[sl], label_names=self.label_names,
                  kind_codes=self.kind_codes[sl], kind_names=self.kind_names,
                  channel_codes=self.channel_codes[sl], channel_ids=self.channel_ids,
                  source=self.source, history=self.history)
        kw.update(changes)
        return EventData(kw.pop("times"), **kw)

    def take(self, idx) -> "EventData":
        """The events at `idx` (indices or a boolean mask), in time order; tables are kept as they are."""
        idx = np.asarray(idx)
        return self._with(np.flatnonzero(idx) if idx.dtype == bool else idx)

    def shifted(self, seconds: float) -> "EventData":
        """Every event `seconds` later (earlier when negative)."""
        if not seconds or not self.n_events:
            return self
        return self._with(times=self.times + float(seconds))

    def within(self, t_a: float, t_b: float) -> tuple["EventData", int]:
        """The events inside [t_a, t_b) (a signal's span: its first sample's time to just after its last),
        cut to it: an event that starts before t_a starts at t_a, one that ends after t_b ends at t_b
        (its duration shrinks). Returns (events, how many were cut)."""
        t, d = self.times, self.durations
        inside = np.where(d > 0, (t < t_b) & (t + d > t_a), (t >= t_a) & (t < t_b))
        part = self.take(inside)
        start, stop = np.maximum(part.times, t_a), np.minimum(part.times + part.durations, t_b)
        cut = int(np.count_nonzero((part.times < t_a) | (part.times + part.durations > t_b)))
        if not cut:
            return part, 0
        return part._with(times=start, durations=np.where(part.durations > 0, stop - start, 0.0)), cut

    def renumbered(self, old_to_new) -> tuple["EventData", int]:
        """Channel events moved to new channel ids: `old_to_new` is {old id: new id} or [(old id, new id)]
        (a channel copied twice gets its events twice). Events of channels not in it are dropped; common
        events stay. Returns (events, how many channel events were dropped)."""
        pairs = old_to_new.items() if isinstance(old_to_new, dict) else old_to_new
        targets: dict = {}
        for old, new in pairs:
            targets.setdefault(_id(old), []).append(_id(new))
        codes = self.channel_codes
        mapped = np.array([cid in targets for cid in self.channel_ids], bool)
        on_channel = codes >= 0
        dropped = int(np.count_nonzero(on_channel & ~mapped[np.maximum(codes, 0)])) if len(mapped) else \
            int(np.count_nonzero(on_channel))
        parts = [self.take(~on_channel)]
        for r in range(max((len(v) for v in targets.values()), default=0)):
            index = {}
            remap = np.full(len(self.channel_ids), -2, np.int64)
            for i, cid in enumerate(self.channel_ids):
                news = targets.get(cid, [])
                if len(news) > r:
                    remap[i] = index.setdefault(news[r], len(index))
            new_ids = list(index)
            keep = on_channel & (remap[np.maximum(codes, 0)] >= 0) if len(remap) else np.zeros(len(codes), bool)
            if keep.any():
                idx = np.flatnonzero(keep)
                parts.append(self._with(idx, channel_codes=remap[codes[idx]], channel_ids=new_ids))
        return EventData.combine(parts, source=self.source, history=self.history), dropped

    def without_channels(self) -> tuple["EventData", int]:
        """Only the common events (for data whose channels are no electrodes any more, e.g. ICA components).
        Returns (events, how many channel events were dropped)."""
        n = self.n_channel_events
        return (self.take(self.channel_codes < 0) if n else self), n

    def matching(self, other: "EventData", tol: float) -> np.ndarray:
        """Boolean mask: the events that `other` also has — same kind, label and channel, and time and duration
        within `tol` seconds (e.g. half a sample: the same trigger seen in two recordings of one session)."""
        found = np.zeros(self.n_events, bool)
        if not self.n_events or not other.n_events:
            return found
        groups: dict[tuple, list[int]] = {}
        for j, key in enumerate(zip(other.kinds, other.labels, other.event_channels)):
            groups.setdefault(key, []).append(j)  # in time order: other is sorted
        groups = {k: np.asarray(v) for k, v in groups.items()}
        for i, key in enumerate(zip(self.kinds, self.labels, self.event_channels)):
            js = groups.get(key)
            if js is None:
                continue
            t, d = self.times[i], self.durations[i]
            ts = other.times[js]
            for j in js[np.searchsorted(ts, t - tol):np.searchsorted(ts, t + tol, side="right")]:
                if abs(other.durations[j] - d) <= tol:
                    found[i] = True
                    break
        return found

    @staticmethod
    def combine(parts: list["EventData"], source=None, history=None) -> "EventData":
        """All events of `parts` in one EventData (time order; ties keep the order of `parts`)."""
        parts = [p for p in parts if p.n_events]
        if len(parts) == 1 and source is None and history is None:
            return parts[0]
        tables = {"label": {}, "kind": {}, "channel": {}}
        codes = {"label": [], "kind": [], "channel": []}
        for p in parts:
            for what, names, c in (("label", p.label_names, p.label_codes), ("kind", p.kind_names, p.kind_codes),
                                   ("channel", p.channel_ids, p.channel_codes)):
                index = tables[what]
                remap = np.array([index.setdefault(s, len(index)) for s in names] + [COMMON], np.int64)
                codes[what].append(remap[c] if len(c) else np.zeros(0, np.int64))  # code -1 -> last = COMMON
        cat = lambda arrays: np.concatenate(arrays) if arrays else np.zeros(0)  # noqa: E731
        return EventData(cat([p.times for p in parts]), durations=cat([p.durations for p in parts]),
                         label_codes=cat(codes["label"]).astype(np.int64), label_names=list(tables["label"]),
                         kind_codes=cat(codes["kind"]).astype(np.int64), kind_names=list(tables["kind"]),
                         channel_codes=cat(codes["channel"]).astype(np.int64), channel_ids=list(tables["channel"]),
                         source=source if source is not None else (parts[0].source if parts else {}),
                         history=history if history is not None else (parts[0].history if parts else []))

    # description -----------------------------------------------------------------------------------
    def summary(self) -> dict:
        out = {"type": self.label, "events": self.n_events}
        if self.n_events:
            out["span"] = f"{self.times[0]:.3f}–{self.times[-1]:.3f} s"
        for key, counts in (("kinds", self.kind_counts()), ("labels", self.label_counts())):
            named = {k: v for k, v in counts.items() if k}
            if named:
                text = ", ".join(f"{k}×{v}" for k, v in list(named.items())[:4])
                out[key] = text + (" …" if len(named) > 4 else "")
        n_ch = self.n_channel_events
        if n_ch:
            used = len(set(self.channel_codes[self.channel_codes >= 0].tolist()))
            out["on channels"] = f"{n_ch} on {used} channel{'s' if used != 1 else ''}"
        return out

    def details(self) -> dict:
        d = dict(self.summary(), name=self.source.get("name", "-"))
        if any(self.kind_names):
            d["kind counts"] = self.kind_counts()
        d["label counts"] = self.label_counts()
        if np.any(self.durations):
            d["with a duration"] = int(np.count_nonzero(self.durations))
        cols = ["time (s)", "label"] + (["kind"] if any(self.kind_names) else []) + \
               (["duration (s)"] if np.any(self.durations) else []) + (["channel"] if self.n_channel_events else [])
        rows = []
        for i in range(min(50, self.n_events)):
            row = {"time (s)": round(float(self.times[i]), 6), "label": self.labels[i], "kind": self.kinds[i],
                   "duration (s)": round(float(self.durations[i]), 6), "channel": self.event_channels[i]}
            rows.append([row[c] for c in cols])
        d["first events"] = [cols] + rows
        if self.history:
            d["history"] = self.history
        return d

    # persistence: arrays + the name / id tables (kept whole, never shortened) ------------------------
    exact_meta = ("label_names", "kind_names", "channel_ids")

    def _arrays(self):
        return {"times": self.times, "durations": self.durations, "label_codes": self.label_codes,
                "kind_codes": self.kind_codes, "channel_codes": self.channel_codes}

    def _meta(self):
        return dict(label_names=list(self.label_names), kind_names=list(self.kind_names),
                    channel_ids=list(self.channel_ids), source=to_jsonable(self.source), history=self.history)

    @classmethod
    def _from_saved(cls, arrays, meta):
        meta = dict(meta)
        times = arrays["times"]
        n = len(np.ravel(times))
        durations = arrays.get("durations")
        tables = {k: meta.pop(k, None) for k in cls.exact_meta}
        if "label_codes" not in arrays:  # saved before 2026-11-27: labels as a list
            return cls(times, durations=durations, **meta)
        return cls(times, durations=durations,
                   label_codes=arrays["label_codes"], label_names=tables["label_names"] or [""],
                   kind_codes=arrays.get("kind_codes", np.zeros(n, np.uint8)), kind_names=tables["kind_names"] or [""],
                   channel_codes=arrays.get("channel_codes", np.full(n, COMMON, np.int16)),
                   channel_ids=tables["channel_ids"] or [], **meta)
