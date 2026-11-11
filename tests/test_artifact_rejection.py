"""Artifact rejection block: text parsing/formatting, hand + automatic marks, old blocks, params in workspace +
fingerprint, window (automatic marks shown and copied)."""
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
from nims.viewers.artifact_rejection import (BLOCK_NAME, ArtifactParams, format_channels, format_intervals,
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


def test_block_registered_as_preprocess_block_with_a_window():
    spec = PROCESSORS[BLOCK_NAME]
    assert spec.category == "Preprocess" and spec.window == BLOCK_NAME   # marks artifacts, keeps the data's structure
    assert spec.params_cls is ArtifactParams
    assert set(spec.fixed_inputs()) == {"in"} and set(spec.outputs) == {"out"}


def test_compute_add_and_replace_modes():
    spec = PROCESSORS[BLOCK_NAME]
    x = annotate(sig(), intervals=[[1.0, 2.0]], channels=[4])
    p = ArtifactParams(intervals="5-6; 1.5-2.5", bad_channels="2")
    y = spec.run(p, {"in": x})["out"]
    assert y.bad_intervals == [[1.0, 2.5], [5.0, 6.0]] and y.bad_channels == [4, 2]
    assert y.data is x.data  # never cut / copied
    y = spec.run(dataclasses.replace(p, mode="replace"), {"in": x})["out"]
    assert y.bad_intervals == [[1.5, 2.5], [5.0, 6.0]] and y.bad_channels == [2]
    # empty params: pass-through of the upstream marks
    y = spec.run(ArtifactParams(), {"in": x})["out"]
    assert y.bad_intervals == [[1.0, 2.0]] and y.bad_channels == [4]


def test_compute_warns_and_raises():
    spec = PROCESSORS[BLOCK_NAME]
    x = sig()  # 0..20 s
    with collect() as w:
        y = spec.run(ArtifactParams(intervals="30-31", bad_channels="2, 99"), {"in": x})["out"]
    assert y.bad_channels == [2] and y.bad_intervals == [[30.0, 31.0]]
    assert any("99" in m for m in w.messages) and any("outside" in m for m in w.messages)
    assert "interval" in _raises(lambda: spec.run(ArtifactParams(intervals="oops"), {"in": x})).lower()


def test_marks_reach_downstream_and_survive_workspace_save():
    g = Graph()
    d = g.add_node(DataNode())
    d.data = sig()
    m = g.add_node(ProcessorNode(BLOCK_NAME))
    hp = g.add_node(ProcessorNode("Frequency filter", {"mode": "High-pass", "low": 200.0}))
    ram = g.add_node(SinkNode("ram"))
    g.connect(d, "out", m, "in")
    g.connect(m, "out", hp, "in")
    g.connect(hp, "out", ram, "in")
    eng = Engine(log=lambda *_: None, cache=OutputCache())
    assert eng.run(g) == []
    assert ram.result.bad_intervals == [] and ram.result.bad_channels == []
    fp0 = eng.fingerprint(g, hp)
    m.set_params(dataclasses.replace(m.params, intervals="2.5-3.25", bad_channels="3"))
    assert eng.fingerprint(g, hp) != fp0  # marks are params -> downstream recomputes
    assert eng.run(g) == []
    assert ram.result.bad_intervals == [[2.5, 3.25]] and ram.result.bad_channels == [3]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ws.nimsws")
        ws = Workspace(graph=g)
        ws.save(path)
        ws2 = Workspace.load(path)
        m2 = next(n for n in ws2.graph.nodes.values() if isinstance(n, ProcessorNode) and n.processor == BLOCK_NAME)
        assert m2.params.intervals == "2.5-3.25" and m2.params.bad_channels == "3" and m2.params.mode == "add"


# --- hand + automatic marks in one block ------------------------------------------------------
def _spiky(t0=0.0):
    x = sig(t0=t0)
    x.data[0, 3000:3004] += 200.0   # spike at 3.0 s -> found automatically
    return x


def test_hand_and_automatic_marks_both_apply():
    spec = PROCESSORS[BLOCK_NAME]
    x = annotate(_spiky(), intervals=[[0.5, 0.6]], channels=[4])
    auto = dict(auto=True, jump=False, flat=False, padding_ms=0.0, min_gap_ms=0.0)
    y = spec.run(ArtifactParams(intervals="10-11", bad_channels="2", **auto), {"in": x})["out"]
    assert [0.5, 0.6] in y.bad_intervals and [10.0, 11.0] in y.bad_intervals
    assert any(a <= 3.0 <= b and b - a < 0.05 for a, b in y.bad_intervals)
    assert y.bad_channels == [4, 2] and y.history[-1]["report"]["intervals"] == 1
    off = spec.run(ArtifactParams(intervals="10-11"), {"in": x})["out"]
    assert not any(a <= 3.0 <= b for a, b in off.bad_intervals)       # detection off: hand marks only
    rep = spec.run(ArtifactParams(intervals="10-11", mode="replace", **auto), {"in": x})["out"]
    assert [0.5, 0.6] not in rep.bad_intervals and rep.bad_channels == []
    assert [10.0, 11.0] in rep.bad_intervals and any(a <= 3.0 <= b for a, b in rep.bad_intervals)


def test_old_manual_and_auto_blocks_load_as_one_block():
    g = Graph()
    d = g.add_node(DataNode())
    d.data = _spiky()
    old = {"nodes": [
        {"type": "processor", "id": "m", "title": "Artifact rejection (manual)", "pos": [0, 0],
         "processor": "Artifact rejection (manual)", "params": {"intervals": "1-2", "bad_channels": "3"}},
        {"type": "processor", "id": "a", "title": "Spikes only", "pos": [0, 0],
         "processor": "Artifact rejection (auto)",
         "params": {"amp_k": 6.0, "jump": False, "replace_existing": True, "padding_ms": 0.0}}],
        "links": []}
    g2 = Graph.from_dict(old)
    m, a = g2.nodes["m"], g2.nodes["a"]
    assert m.processor == a.processor == BLOCK_NAME and m.spec is not None and a.spec is not None
    assert m.title == BLOCK_NAME and a.title == "Spikes only"  # default titles follow, own titles stay
    assert m.params.intervals == "1-2" and m.params.bad_channels == "3" and not m.params.auto
    assert a.params.auto and a.params.amp_k == 6.0 and not a.params.jump and a.params.mode == "replace"


def test_window_shows_and_copies_automatic_marks():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import time

    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from nims.gui.main_window import MainWindow

    def pump(cond, timeout=20.0):
        end = time.time() + timeout
        while time.time() < end:
            app.processEvents()
            if cond():
                return True
            time.sleep(0.02)
        return cond()

    w = MainWindow()
    win = None
    try:
        d = w.graph.add_node(DataNode())
        d.data = _spiky()
        node = w.graph.add_node(ProcessorNode(BLOCK_NAME))
        w.graph.connect(d, "out", node, "in")
        win = w.open_viewer(node)
        assert pump(lambda: win.sig is not None)
        assert not win._auto_form.isRowVisible(win._auto_controls["amp_k"])  # settings only when on
        win.add_interval(10.0, 11.0)
        win.set_auto(True, jump=False, flat=False, padding_ms=0.0, min_gap_ms=0.0)
        assert win._auto_form.isRowVisible(win._auto_controls["amp_k"])
        assert not win._auto_form.isRowVisible(win._auto_controls["jump_k"])  # jump detector off
        assert pump(lambda: len(win.auto_intervals()) == 1)
        (a, b), = win.auto_intervals()
        assert a <= 3.0 <= b and win.own_intervals() == [[10.0, 11.0]]  # hand marks are not repeated
        win.jump_to(3.0)
        pump(lambda: bool(win._auto_items), 5)
        assert any(item.kind == "auto" and not item.movable for item in win._auto_items.values())
        win.copy_auto_marks()
        assert not node.params.auto and win.auto_intervals() == []
        assert len(win.own_intervals()) == 2 and any(x0 <= 3.0 <= x1 for x0, x1 in win.own_intervals())
    finally:
        if win is not None:
            win.close()
        w.live.wait(5000)
        w.dirty = False
        w.close()
