"""Block: Set start time — move a recording on the time axis so it starts at a chosen time (0 s by default).

Some recorders store the time of the recorder's clock, not of the file: a Blackrock .ns5 started 27 min
after the NSP was switched on begins at t = 1609.45 s. Put this block right after the reader to count
time from the start of the file instead (or from any other start time, e.g. to line two files up).

The samples are not changed, only the times: t0 becomes the new start, and the recording's events and
artifact (bad) intervals move by the same amount, so they stay on the same samples. Bad channels,
channel numbers / names and the sampling rate are kept.
"""
from __future__ import annotations

from dataclasses import dataclass

from nims.api import SignalData, param, processor, to_dict

BLOCK_NAME = "Set start time"


@dataclass
class SetStartTimeParams:
    start: float = param(0.0, label="New start time (s)", decimals=6, recording=True,
                         help="Time of the first sample in the output (0 = count from the start of the file)")


def memory(p: SetStartTimeParams, inputs) -> int:
    """Bytes needed: none to speak of (the samples are not copied)."""
    return 0


@processor(BLOCK_NAME, inputs={"in": SignalData}, outputs={"out": SignalData},
           params=SetStartTimeParams, memory=memory, lazy=True)   # the samples pass through untouched
def set_start_time(p: SetStartTimeParams, **inputs) -> SignalData:
    """Shift the recording so its first sample is at the new start time (0 s by default). Events and
    artifact intervals move with it; the samples are unchanged."""
    x: SignalData = inputs["in"]
    shift = float(p.start) - float(x.t0)
    step = {"op": BLOCK_NAME, **to_dict(p), "t0_in": float(x.t0), "shift_s": shift}
    return x.derive(x.data, step, t0=float(p.start),
                    events=x.events.shifted(shift),
                    bad_intervals=[[a + shift, b + shift] for a, b in x.bad_intervals])
