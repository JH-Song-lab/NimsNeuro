"""Rules every data type keeps (the results that flow between blocks), checked on every registered type.

A new type (tools/new_module.py datatype) needs one sample in tests/helpers/samples.py; then it is covered here.
"""
from __future__ import annotations

import os
import tempfile

from helpers.compare import check, same, snapshot
from helpers.samples import kind_of, sample
from nims.framework.datatype import DATA_TYPES, ChannelData, DataObject


def types() -> list[type]:
    return [DATA_TYPES[k] for k in sorted(DATA_TYPES)]


def test_every_type_has_a_sample_for_the_tests():
    problems = []
    for t in types():
        try:
            kind_of(t)
        except KeyError as e:
            problems.append(str(e))
    check(problems)


def test_every_type_has_a_name_and_a_summary():
    problems = []
    for t in types():
        if t.label == DataObject.label:
            problems.append(f"{t.__name__}: no label (shown on ports and in menus)")
        s = sample(t).summary()
        if not (isinstance(s, dict) and s.get("type")):
            problems.append(f"{t.__name__}: summary() should be a dict with a 'type' entry, got {s!r}")
    check(problems)


def test_every_type_saves_and_loads_back_unchanged():
    problems = []
    with tempfile.TemporaryDirectory() as tmp:
        for t in types():
            x = sample(t)
            path = os.path.join(tmp, f"{t.kind}.npz")
            x.save(path)
            back = DataObject.load(path)
            if type(back) is not t or not same(snapshot(x), snapshot(back)):
                problems.append(f"{t.__name__}: comes back different after save / load")
    check(problems)


def test_channel_data_derive_keeps_marks_and_adds_a_step():
    problems = []
    for t in types():
        if not issubclass(t, ChannelData):
            continue
        x = sample(t)
        x.bad_channels, x.bad_intervals = [x.channels[0]], [[0.1, 0.2]]
        y = x.derive(getattr(x, "data", None), {"op": "test step"}) if hasattr(x, "data") else None
        if y is not None:
            if (y.channels, y.bad_channels, y.bad_intervals, y.fs) != (x.channels, x.bad_channels, x.bad_intervals,
                                                                        x.fs):
                problems.append(f"{t.__name__}: derive() lost channels, bad marks or fs")
            if y.history[-1] != {"op": "test step"} or len(y.history) != len(x.history) + 1:
                problems.append(f"{t.__name__}: derive() should add exactly the given step to history")
        kw = x.inherit()
        if kw.get("fs") != x.fs or list(kw.get("channels", [])) != list(x.channels):
            problems.append(f"{t.__name__}: inherit() should carry fs and channels")
    check(problems)
