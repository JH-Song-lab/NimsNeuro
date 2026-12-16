"""Attach events: Add keeps the recording's events and adds the connected ones (each event once), Replace puts the
connected ones in their place; both cut to the signal and drop events of channels it does not have."""
import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.warnings import collect
from nims.framework.datatype import EventData, SignalData

load_plugins()
FS = 1000.0
BLOCK = "Attach events"


def recording():
    """2 s on channels 1, 2 starting at 10 s, with a trigger and a stimulation on channel 2."""
    return SignalData(data=np.zeros((2, 2000), np.float32), fs=FS, t0=10.0, channels=[1, 2],
                      events=EventData([10.5, 11.0], labels=["trig", "stim"], kinds=["TTL", ""], channels=[None, 2]))


def run(x, ev, **params):
    spec = PROCESSORS[BLOCK]
    with collect() as w:
        y = spec.run(spec.params_cls(**params), {"in": x, "events": ev})["out"]
    return y, w.messages


BEHAVIOUR = EventData([9.0, 10.5 + 0.0004, 10.8, 11.9, 11.2],
                      labels=["early", "trig", "lick", "reach", "stim"],
                      durations=[0.0, 0.0, 0.0, 0.5, 0.0],
                      kinds=["", "TTL", "video", "video", ""],
                      channels=[None, None, None, None, 7])  # 7: no such channel


def test_add_keeps_the_recordings_events_and_adds_each_event_once():
    x = recording()
    y, warnings = run(x, BEHAVIOUR, mode="Add")
    ev = y.events
    assert np.allclose(ev.times, [10.5, 10.8, 11.0, 11.9]) and ev.labels == ["trig", "lick", "stim", "reach"]
    assert ev.kinds == ["TTL", "video", "", "video"] and ev.event_channels == [None, None, 2, None]
    assert np.allclose(ev.durations, [0.0, 0.0, 0.0, 0.1])  # reach 11.9–12.4 cut at the end (12 s)
    assert any("1 event(s) outside" in m for m in warnings)  # early, 9 s
    assert any("1 event(s) running over" in m for m in warnings)  # reach
    assert any("1 event(s) of channels the recording does not have" in m for m in warnings)  # channel 7
    assert any("1 event(s) the recording already has" in m for m in warnings)  # trig 0.4 ms later
    assert y.data is x.data and y.history[-1]["op"] == BLOCK  # samples untouched
    assert x.events.labels == ["trig", "stim"]  # input untouched


def test_replace_puts_the_connected_events_in_place_of_the_recordings():
    y, warnings = run(recording(), BEHAVIOUR, mode="Replace")
    assert y.events.labels == ["trig", "lick", "reach"] and y.events.kinds == ["TTL", "video", "video"]
    assert not any("already has" in m for m in warnings)
    y, warnings = run(recording(), EventData(), mode="Replace")
    assert y.n_events == 0 and any("no events connected" in m and "now has none" in m for m in warnings)


def test_attached_events_move_with_the_signal():
    y, _ = run(recording(), BEHAVIOUR, mode="Add")
    spec = PROCESSORS["Set start time"]
    z = spec.run(spec.params_cls(start=0.0), {"in": y})["out"]
    assert np.allclose(z.events.times, [0.5, 0.8, 1.0, 1.9])
    back = PROCESSORS["Events"]
    out = back.run(back.params_cls(source="From recording", only="lick"), {"in": z})["out"]
    assert np.allclose(out.times, [0.8]) and out.kinds == ["video"]


def test_events_from_recording_keep_duration_kind_and_channel():
    spec = PROCESSORS["Events"]
    out = spec.run(spec.params_cls(source="From recording"), {"in": recording()})["out"]
    assert out.labels == ["trig", "stim"] and out.kinds == ["TTL", ""] and out.event_channels == [None, 2]
