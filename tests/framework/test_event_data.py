"""EventData: every event has a time, a duration, a kind and a label; kinds and labels are kept as codes into
name tables. The four facts stay together through sorting, selection, shifting and Save -> Load (also inside a
signal, and with more events than the JSON metadata lists are allowed to hold)."""
import os
import tempfile

import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core.registry import find_reader
from nims.framework.datatype import DataObject, EventData, SignalData
from nims.framework.io.writer_registry import write

load_plugins()
TMP = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)


def sample() -> EventData:
    return EventData(times=[3.0, 1.0, 2.0, 1.0], durations=[0.0, 0.5, 0.0, 0.25],
                     kinds=["Keyboard", "TextMark", "Keyboard", ""], labels=["a", "trial start", "b", "a"])


def test_four_facts_stay_together_sorted_by_time():
    ev = sample()
    assert list(ev.times) == [1.0, 1.0, 2.0, 3.0]  # ties keep their order
    assert list(ev.durations) == [0.5, 0.25, 0.0, 0.0]
    assert ev.kinds == ["TextMark", "", "Keyboard", "Keyboard"]
    assert ev.labels == ["trial start", "a", "b", "a"]
    assert ev.kind_names == ["Keyboard", "TextMark", ""] and ev.label_names == ["a", "trial start", "b"]
    assert ev.label_codes.dtype == np.uint8 and list(ev.label_codes) == [1, 0, 2, 0]
    assert ev.label_counts() == {"a": 2, "trial start": 1, "b": 1}
    assert ev.kind_counts() == {"Keyboard": 2, "TextMark": 1, "": 1}


def test_select_by_label_and_kind():
    ev = sample()
    assert list(ev.select(["a"])) == [1, 3]
    assert list(ev.select(kinds=["Keyboard"])) == [2, 3]
    assert list(ev.select(["a"], kinds=["Keyboard"])) == [3]
    assert list(ev.select()) == [0, 1, 2, 3] and list(ev.select(["none"])) == []


def test_take_and_shifted_make_new_events_and_leave_the_original():
    ev = sample()
    part = ev.take(ev.select(kinds=["Keyboard"]))
    assert list(part.times) == [2.0, 3.0] and part.labels == ["b", "a"] and part.kinds == ["Keyboard"] * 2
    later = ev.shifted(10.0)
    assert list(later.times) == [11.0, 11.0, 12.0, 13.0]
    assert later.labels == ev.labels and later.kinds == ev.kinds and list(later.durations) == list(ev.durations)
    assert list(ev.times) == [1.0, 1.0, 2.0, 3.0]


def test_texts_or_codes_give_the_same_events():
    ev = sample()
    same = EventData(ev.times, durations=ev.durations, label_codes=ev.label_codes, label_names=ev.label_names,
                     kind_codes=ev.kind_codes, kind_names=ev.kind_names)
    assert same.labels == ev.labels and same.kinds == ev.kinds


def assert_same(a: EventData, b: EventData):
    np.testing.assert_array_equal(a.times, b.times)
    np.testing.assert_array_equal(a.durations, b.durations)
    assert a.labels == b.labels and a.kinds == b.kinds


def test_many_events_with_unique_labels_survive_npz():
    """More than 100,000 events (and names): once the labels were saved as "<list len=…>" and came back empty."""
    n = 150_000
    ev = EventData(times=np.arange(n) * 0.01, labels=[f"msg {i}" for i in range(n)],
                   kinds=["TextMark" if i % 3 else "Keyboard" for i in range(n)])
    assert ev.label_codes.dtype == np.int32
    x = SignalData(data=np.zeros((1, 10), np.float32), fs=1000.0, events=ev)
    for obj, name in ((ev, "ev.npz"), (x, "sig.npz")):
        path = os.path.join(TMP.name, name)
        obj.save(path)
        back = DataObject.load(path)
        assert_same(back if isinstance(back, EventData) else back.events, ev)


def test_signal_events_with_kinds_and_durations_survive_npz_and_mat():
    x = SignalData(data=np.ones((2, 500), np.float32), fs=1000.0, t0=0.75, channels=[1, 2], events=sample())
    for name, opts in (("s.npz", {}), ("s5.mat", {"version": "5"}), ("s73.mat", {"version": "7.3"})):
        path = write(x, os.path.join(TMP.name, name), **opts)
        spec = find_reader(path)
        y = spec.func(path)
        assert_same(y.events, x.events)


def test_a_signal_without_events_has_empty_events():
    x = SignalData(data=np.zeros((1, 10), np.float32), fs=100.0)
    assert x.n_events == 0 and x.events.labels == [] and x.events.kinds == []
    path = os.path.join(TMP.name, "none.npz")
    x.save(path)
    assert DataObject.load(path).n_events == 0


def channel_sample() -> EventData:
    return EventData([1.0, 2.0, 3.0, 4.0], labels=["stim", "trig", "stim", "stim"], channels=[5, None, "Fp1", 5])


def test_channel_of_each_event_with_common_events():
    ev = channel_sample()
    assert ev.event_channels == [5, None, "Fp1", 5] and ev.n_channel_events == 3
    assert ev.channel_ids == [5, "Fp1"] and list(ev.channel_codes) == [0, -1, 1, 0]
    only, n = ev.without_channels()
    assert only.labels == ["trig"] and n == 3


def test_renumbered_moves_copies_and_drops_channel_events():
    ev = channel_sample()
    moved, dropped = ev.renumbered({5: 1})  # Fp1 is gone
    assert moved.event_channels == [1, None, 1] and list(moved.times) == [1.0, 2.0, 4.0] and dropped == 1
    twice, dropped = ev.renumbered([(5, 1), (5, 7), ("Fp1", "Fp1")])
    assert list(twice.times) == [1.0, 1.0, 2.0, 3.0, 4.0, 4.0] and dropped == 0
    assert twice.event_channels == [1, 7, None, "Fp1", 1, 7]


def test_matching_and_combine_compare_channels():
    a = EventData([1.0], labels=["stim"], channels=[5])
    b = EventData([1.0, 1.0], labels=["stim", "stim"], channels=[5, 6])
    assert list(b.matching(a, 1e-3)) == [True, False]
    both = EventData.combine([a, EventData([0.5], labels=["stim"], channels=["Fp1"]), EventData([2.0])])
    assert both.event_channels == ["Fp1", 5, None] and both.labels == ["stim", "stim", ""]


def test_channel_events_survive_save_and_load_with_number_and_text_ids():
    x = SignalData(data=np.zeros((2, 100), np.float32), fs=100.0, channels=[5, "Fp1"], events=channel_sample())
    for name, opts in (("c.npz", {}), ("c5.mat", {"version": "5"}), ("c73.mat", {"version": "7.3"})):
        y = find_reader(path := write(x, os.path.join(TMP.name, name), **opts)).func(path)
        assert y.events.event_channels == [5, None, "Fp1", 5], name
    ev = channel_sample()
    path = os.path.join(TMP.name, "ce.npz")
    ev.save(path)
    assert DataObject.load(path).event_channels == [5, None, "Fp1", 5]
