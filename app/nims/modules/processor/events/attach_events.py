"""Block: Attach events — put events into a recording, so they travel with it.

Inputs  "in"      continuous signal
        "events"  Events (from the Events block — typed, periodic, a trigger channel, a CSV of behaviour marks —,
                  Oscillation events, Burst detection, …)
Output  "out"     the same signal (samples unchanged) whose recording events are:
  * Add:      its own events plus the connected ones. A connected event the recording already has (same kind,
              label and channel, time and duration within half a sample) is kept once (warning with the count).
  * Replace:  the connected events only; the recording's own events are dropped.

Like the recording's own events, attached events are cut to the signal: an event running over its start or end
is cut to it, one outside it is dropped, and an event of a channel the signal does not have is dropped (warnings
say how many). After this block the events move with the signal through Time editor, Stitch, Channel editor, …
and are saved with it; the Events block ("From recording") gives them back as their own Events output.
"""
from __future__ import annotations

from dataclasses import dataclass

from nims.api import EventData, SignalData, param, processor, to_dict, warn

BLOCK_NAME = "Attach events"
ADD, REPLACE = "Add", "Replace"
MODES = [ADD, REPLACE]


@dataclass
class AttachEventsParams:
    mode: str = param(ADD, label="Mode", choices=MODES,
                      help="Add: keep the recording's events and add these. Replace: only these events")


def attach(x: SignalData, ev: EventData, mode: str) -> tuple[EventData, dict]:
    """(the signal's new events, counts for the warnings and the history)."""
    if mode not in MODES:
        raise ValueError(f"{BLOCK_NAME}: unknown mode {mode!r} (use {' or '.join(MODES)}).")
    fs = float(x.fs)
    inside, n_cut = ev.within(x.t0, x.t0 + x.duration)
    known, n_channel = inside.renumbered([(c, c) for c in x.channels])
    counts = {"given": ev.n_events, "outside": ev.n_events - inside.n_events, "cut": n_cut,
              "unknown channel": n_channel, "already there": 0}
    if mode == REPLACE:
        return known, counts
    same = known.matching(x.events, 0.5 / fs) if x.n_events else None
    if same is not None and same.any():
        counts["already there"] = int(same.sum())
        known = known.take(~same)
    return EventData.combine([x.events, known], source=x.events.source, history=x.events.history), counts


@processor(BLOCK_NAME, inputs={"in": SignalData, "events": EventData}, outputs={"out": SignalData},
           params=AttachEventsParams, lazy=True, memory=lambda p, inputs: 0)
def attach_events(p: AttachEventsParams, **inputs) -> SignalData:
    """Put the connected events into the recording (added to its own events, or in their place) so they move
    and are saved with it."""
    x: SignalData = inputs["in"]
    ev: EventData = inputs["events"]
    events, n = attach(x, ev, p.mode)
    if n["outside"]:
        warn(f"{BLOCK_NAME}: {n['outside']} event(s) outside the recording were left out")
    if n["cut"]:
        warn(f"{BLOCK_NAME}: {n['cut']} event(s) running over the start or end of the recording were cut to it "
             f"(their start or duration changed)")
    if n["unknown channel"]:
        warn(f"{BLOCK_NAME}: {n['unknown channel']} event(s) of channels the recording does not have were left out")
    if n["already there"]:
        warn(f"{BLOCK_NAME}: {n['already there']} event(s) the recording already has were kept once")
    if not ev.n_events:
        warn(f"{BLOCK_NAME}: no events connected" + (" — the recording now has none" if p.mode == REPLACE else ""))
    step = {"op": BLOCK_NAME, **to_dict(p), "events_in": int(ev.n_events), "events_out": int(events.n_events)}
    return x.derive(x.data, step, events=events)
