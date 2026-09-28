"""Manual artifact rejection block: text parsing/formatting, compute, params in workspace + fingerprint."""
import dataclasses
import os
import tempfile

import numpy as np

from nims.core import load_plugins
from nims.core.registry import PROCESSORS
from nims.core.warnings import collect
from nims.data import SignalData
from nims.data.annotations import annotate
from nims.graph.cache import OutputCache
from nims.graph.engine import Engine
from nims.graph.model import DataNode, Graph, ProcessorNode, SinkNode
from nims.graph.serialize import Workspace
from nims.viewers.artifact_manual import (BLOCK_NAME, ArtifactManualParams, format_channels, format_intervals,
                                          parse_channels, parse_intervals, resolve_channels)

load_plugins()


def sig(n_ch=4, n=20000, fs=1000.0, t0=0.0):
    rng = np.random.default_rng(0)
    return SignalData(data=rng.normal(size=(n_ch, n)).astype(np.float32), fs=fs, t0=t0,
                      channels=list(range(1, n_ch + 1)))


def _raises(fn, *a):
    try:
        fn(*a)
    except ValueError as e:
        return str(e)
    raise AssertionError(f"no ValueError for {a!r}")


def test_parse_intervals_formats():
    assert parse_intervals("") == [] and parse_intervals("  ") == []
    assert parse_intervals("12.30-12.85; 40.1-41.0") == [[12.3, 12.85], [40.1, 41.0]]
    # other separators, units, reversed pairs, overlap merge, new lines
    assert parse_intervals("41 - 40.1, 1..2\n3 to 4s ; 3.5-5") == [[1.0, 2.0], [3.0, 5.0], [40.1, 41.0]]
    assert parse_intervals("[[1, 2], [1.5, 3]]") == [[1.0, 3.0]]
    assert parse_intervals("1e1-1.1e1") == [[10.0, 11.0]]
    assert parse_intervals("-0.5-0.5") == [[-0.5, 0.5]]


def test_parse_intervals_garbage_raises_clear_error():
    for bad in ("abc", "1-", "12:30-13", "1-2-3", "[1, 2]", "[[1, 'x']]"):
        assert "interval" in _raises(parse_intervals, bad).lower()
    assert "Empty" in _raises(parse_intervals, "1-1")


def test_format_intervals_roundtrip_and_never_shrinks():
    text = format_intervals([[40.1, 41.0], [12.3, 12.85], [12.8, 13.0]])
    assert text == "12.3-13; 40.1-41"
    assert parse_intervals(text) == [[12.3, 13.0], [40.1, 41.0]]
    tiny = format_intervals([[5.00001, 5.00002]])
    a, b = parse_intervals(tiny)[0]
    assert a <= 5.00001 and b >= 5.00002 and b > a
    for iv in ([[1.23456789, 2.00004]], [[0.1, 0.2], [0.3, 0.7]], [[123456.789, 123457.001]]):
        t = format_intervals(iv)
        assert format_intervals(parse_intervals(t)) == t
    assert format_intervals([]) == ""


def test_parse_and_format_channels():
    assert parse_channels("") == []
    assert parse_channels("3, 17") == [3, 17]
    assert parse_channels("1-4; 9 3") == [1, 2, 3, 4, 9]
    assert parse_channels("A-001, B2") == ["A-001", "B2"]
    assert "channel" in _raises(parse_channels, "3, *").lower()
    assert format_channels([1, 2, 3, 4, 9, 17, "A-001"]) == "1-4, 9, 17, A-001"
    assert format_channels([np.int64(5), 6]) == "5, 6"
    assert parse_channels(format_channels([1, 2, 3, 7, 8])) == [1, 2, 3, 7, 8]
    assert resolve_channels([3, "4", 99], [1, 2, 3, 4]) == ([3, 4], [99])
    assert resolve_channels(["7"], ["7", "8"]) == (["7"], [])


def test_block_registered_as_data_editor_viewer():
    spec = PROCESSORS[BLOCK_NAME]
    assert spec.kind == "viewer" and spec.category == "Data Editor" and spec.window == BLOCK_NAME
    assert spec.params_cls is ArtifactManualParams
    assert set(spec.fixed_inputs()) == {"in"} and set(spec.outputs) == {"out"}


def test_compute_add_and_replace_modes():
    spec = PROCESSORS[BLOCK_NAME]
    x = annotate(sig(), intervals=[[1.0, 2.0]], channels=[4])
    p = ArtifactManualParams(intervals="5-6; 1.5-2.5", bad_channels="2")
    y = spec.run(p, {"in": x})["out"]
    assert y.bad_intervals == [[1.0, 2.5], [5.0, 6.0]] and y.bad_channels == [4, 2]
    assert y.data is x.data  # never cut / copied
    y = spec.run(dataclasses.replace(p, mode="replace"), {"in": x})["out"]
    assert y.bad_intervals == [[1.5, 2.5], [5.0, 6.0]] and y.bad_channels == [2]
    # empty params: pass-through of the upstream marks
    y = spec.run(ArtifactManualParams(), {"in": x})["out"]
    assert y.bad_intervals == [[1.0, 2.0]] and y.bad_channels == [4]


def test_compute_warns_and_raises():
    spec = PROCESSORS[BLOCK_NAME]
    x = sig()  # 0..20 s
    with collect() as w:
        y = spec.run(ArtifactManualParams(intervals="30-31", bad_channels="2, 99"), {"in": x})["out"]
    assert y.bad_channels == [2] and y.bad_intervals == [[30.0, 31.0]]
    assert any("99" in m for m in w.messages) and any("outside" in m for m in w.messages)
    assert "interval" in _raises(lambda: spec.run(ArtifactManualParams(intervals="oops"), {"in": x})).lower()


def test_marks_reach_downstream_and_survive_workspace_save():
    g = Graph()
    d = g.add_node(DataNode())
    d.data = sig()
    m = g.add_node(ProcessorNode(BLOCK_NAME))
    hp = g.add_node(ProcessorNode("Highpass"))
    ram = g.add_node(SinkNode("ram"))
    g.connect(d, "out", m, "in")
    g.connect(m, "out", hp, "in")
    g.connect(hp, "out", ram, "in")
    eng = Engine(log=lambda *_: None, cache=OutputCache())
    assert eng.run(g) == []
    assert ram.result.bad_intervals == [] and ram.result.bad_channels == []
    fp0 = eng.fingerprint(g, ram)
    m.set_params(dataclasses.replace(m.params, intervals="2.5-3.25", bad_channels="3"))
    assert eng.fingerprint(g, ram) != fp0  # marks are params -> downstream recomputes
    assert eng.run(g) == []
    assert ram.result.bad_intervals == [[2.5, 3.25]] and ram.result.bad_channels == [3]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ws.nimsws")
        ws = Workspace(graph=g)
        ws.save(path)
        ws2 = Workspace.load(path)
        m2 = next(n for n in ws2.graph.nodes.values() if isinstance(n, ProcessorNode) and n.processor == BLOCK_NAME)
        assert m2.params.intervals == "2.5-3.25" and m2.params.bad_channels == "3" and m2.params.mode == "add"
