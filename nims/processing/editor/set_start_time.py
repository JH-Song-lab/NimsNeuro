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

import numpy as np

from nims.framework.core.params import param, to_dict
from nims.framework.core.registry import processor
from nims.framework.datatype import SignalData

BLOCK_NAME = "Set start time"


@dataclass
class SetStartTimeParams:
    start: float = param(0.0, label="New start time (s)", decimals=6,
                         help="Time of the first sample in the output (0 = count from the start of the file)")


@processor(BLOCK_NAME, inputs={"in": SignalData}, outputs={"out": SignalData},
           params=SetStartTimeParams, category="Data Editor")
def set_start_time(p: SetStartTimeParams, **inputs) -> SignalData:
    """Shift the recording so its first sample is at the new start time (0 s by default). Events and
    artifact intervals move with it; the samples are unchanged."""
    x: SignalData = inputs["in"]
    shift = float(p.start) - float(x.t0)
    step = {"op": BLOCK_NAME, **to_dict(p), "t0_in": float(x.t0), "shift_s": shift}
    return x.derive(x.data, step, t0=float(p.start),
                    event_times=np.asarray(x.event_times, np.float64) + shift,
                    bad_intervals=[[a + shift, b + shift] for a, b in x.bad_intervals])
