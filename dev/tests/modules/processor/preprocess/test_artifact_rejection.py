"""Artifact rejection: interval / channel text, hand and automatic marks (spikes, steps, flat lines, dead
channels, padding, merging), marks reaching later blocks, and its window."""
import dataclasses
import os
import tempfile

import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.warnings import collect
from nims.framework.datatype import SignalData
from nims.framework.datatype.annotations import annotate
from nims.framework.graph.cache import OutputCache
from nims.framework.graph.engine import Engine
from nims.framework.graph.model import DataNode, Graph, ProcessorNode, SinkNode
from nims.framework.graph.serialize import Workspace
from nims.modules.processor.preprocess.artifact_rejection import (BLOCK_NAME, ArtifactParams, format_channels, format_intervals,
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


def test_window_shows_and_copies_automatic_marks():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import time

    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from nims.framework.gui.main_window import MainWindow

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
import time

import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.warnings import collect
from nims.framework.datatype import SignalData
from nims.framework.datatype.annotations import annotate
from nims.modlib.internal.preprocess.artifact_detect import SCOPE_CHANNEL, merge_runs

load_plugins()


def run(name, x, **params):
    spec = PROCESSORS[name]
    return spec.run(spec.params_cls(**params), {"in": x})["out"]


def run_warn(name, x, **params):
    with collect() as w:
        y = run(name, x, **params)
    return y, w.messages


def noise(n_ch=4, seconds=2.0, fs=2000.0, seed=0, t0=0.0, sd=5.0):
    rng = np.random.default_rng(seed)
    data = rng.normal(0, sd, size=(n_ch, int(fs * seconds))).astype(np.float32)
    return SignalData(data=data, fs=fs, channels=list(range(1, n_ch + 1)), t0=t0)


# --- Artifact rejection: automatic detection ---------------------------------------------------------------
FS = 2000.0


def artifact_signal(t0=0.0):
    """8 ch x 20 s of noise (sd 5 µV) with a spike (ch1), a step (ch2), a flat segment (ch3) and a
    dead channel (ch5)."""
    x = noise(n_ch=8, seconds=20.0, fs=FS, seed=3, t0=t0)
    d = x.data
    d[0, 6000:6005] += 500.0                  # spike at 3.0 s
    d[1, 16000:20000] += 150.0                # step up at 8.0 s, back down at 10.0 s
    d[2, 24000:26000] = 7.0                   # flat 12.0 .. 13.0 s
    d[4, :] = 0.0                             # dead channel
    return x


def near(a, b, tol=0.003):
    return abs(a - b) < tol


def test_artifact_detects_spike_step_flat_and_dead_channel():
    x = artifact_signal()
    y, w = run_warn("Artifact rejection", x, auto=True, amplitude=True, amp_k=8.0, jump=True, jump_k=10.0,
                    padding_ms=50.0, min_gap_ms=100.0)
    assert y.bad_channels == [5]
    assert y.data is x.data                                 # marks only, data untouched
    iv = y.bad_intervals
    # spike -> one padded interval around 3.0 s
    spike = [v for v in iv if v[0] < 3.0 < v[1]]
    assert len(spike) == 1 and near(spike[0][0], 2.95) and near(spike[0][1], 3.0025 + 0.05)
    # step 8..10 s: amplitude flags the raised part (150 µV > 8 x 5 µV), jumps flag both edges
    step = [v for v in iv if v[0] < 8.0 < v[1]]
    assert len(step) == 1 and near(step[0][0], 7.95) and near(step[0][1], 10.05)
    # flat segment 12..13 s on ch3 (window-aligned here) -> exactly padded
    assert [11.95, 13.05] in [[round(a, 4), round(b, 4)] for a, b in iv]
    assert len(iv) == 3
    rep = y.history[-1]["report"]
    assert y.history[-1]["op"] == "Artifact rejection" and rep["new_bad_channels"] == [5]
    assert rep["detections"]["flat"] > 0 and rep["detections"]["jump"] > 0 and rep["detections"]["amplitude"] > 0
    assert w == []
    rep_frac = rep["channel_marked_fraction"]
    assert rep_frac[5] == 1.0 and near(rep_frac[2], 2.1 / 20) and near(rep["marked_s"], 0.1025 + 2.1 + 1.1)
    # far too strict thresholds -> most of the recording marked -> warned
    _, w = run_warn("Artifact rejection", x, auto=True, amp_k=1.0, bad_channel_fraction=100.0)
    assert any("% of the recording" in m for m in w)


def test_artifact_flat_and_jump_alone():
    x = artifact_signal(t0=100.0)
    y = run("Artifact rejection", x, auto=True, amplitude=False, jump=False, flat=True, flat_window_ms=100.0,
            padding_ms=0.0, min_gap_ms=0.0)
    assert y.bad_channels == [5]
    assert len(y.bad_intervals) == 1 and near(y.bad_intervals[0][0], 112.0) and near(y.bad_intervals[0][1], 113.0)
    y = run("Artifact rejection", x, auto=True, amplitude=False, jump=True, flat=False, padding_ms=10.0, min_gap_ms=0.0)
    # jumps: spike onset/offset (merged within padding) and both step edges; dead ch5 has no jumps
    starts = [a - 100.0 for a, _ in y.bad_intervals]
    assert len(starts) == 3 and all(near(s, e - 0.0005 - 0.01) for s, e in zip(starts, [3.0, 8.0, 10.0]))
    assert y.bad_channels == []


def test_artifact_padding_and_merge_gap():
    x = noise(n_ch=2, seconds=5.0, fs=FS, seed=4)
    x.data[0, 2000] += 400.0          # 1.00 s
    x.data[1, 2300] += 400.0          # 1.15 s (other channel)
    kw = dict(jump=False, flat=False, padding_ms=50.0)
    merged = run("Artifact rejection", x, auto=True, min_gap_ms=100.0, **kw).bad_intervals
    assert len(merged) == 1 and near(merged[0][0], 0.95) and near(merged[0][1], 1.2005)
    split = run("Artifact rejection", x, auto=True, min_gap_ms=0.0, **kw).bad_intervals
    assert len(split) == 2 and near(split[0][1], 1.0505) and near(split[1][0], 1.10)
    none = run("Artifact rejection", x, auto=True, min_gap_ms=0.0, padding_ms=0.0, jump=False, flat=False,
               amp_k=0.0, amp_abs_uv=1000.0)
    assert none.bad_intervals == [] and none.history[-1]["report"]["intervals"] == 0
    absolute = run("Artifact rejection", x, auto=True, amp_k=0.0, amp_abs_uv=300.0, min_gap_ms=0.0, **kw)
    assert len(absolute.bad_intervals) == 2


def test_artifact_replace_vs_add_and_existing_bad_channels():
    x = artifact_signal()
    x.data[6, 30000:30004] += 800.0   # spike on ch7 at 15 s, but ch7 is already marked bad
    x = annotate(x, intervals=[[0.5, 0.6]], channels=[7])
    kw = dict(jump=False, flat=False, padding_ms=0.0, min_gap_ms=0.0, channels="1, 7")
    added = run("Artifact rejection", x, auto=True, **kw)
    assert added.bad_channels == [7] and [0.5, 0.6] in added.bad_intervals
    assert len(added.bad_intervals) == 2 and not any(v[0] <= 15.0 <= v[1] for v in added.bad_intervals)
    replaced = run("Artifact rejection", x, auto=True, mode="replace", **kw)
    assert [0.5, 0.6] not in replaced.bad_intervals and replaced.bad_channels == []
    assert any(v[0] <= 15.0 <= v[1] for v in replaced.bad_intervals)   # ch7 checked again
    # per-channel scope: only bad channels; fraction 0 -> any detection marks the channel
    per = run("Artifact rejection", artifact_signal(), auto=True, scope=SCOPE_CHANNEL, bad_channel_fraction=0.0)
    assert per.bad_intervals == [] and sorted(per.bad_channels) == [1, 2, 3, 5]
    per = run("Artifact rejection", artifact_signal(), auto=True, scope=SCOPE_CHANNEL, bad_channel_fraction=8.0)
    assert per.bad_channels == [2, 5]  # step on ch2 covers 10.5 % of the time, flat ch3 5.5 %
    per = run("Artifact rejection", x, auto=True, scope=SCOPE_CHANNEL, bad_channel_fraction=8.0,
              mode="replace", channels="1-6")
    assert per.bad_intervals == [] and per.bad_channels == [2, 5]   # replace: upstream marks dropped
    # any-channel scope with a fraction: ch2 becomes a bad channel, its step is no interval
    y = run("Artifact rejection", artifact_signal(), auto=True, bad_channel_fraction=8.0)
    assert y.bad_channels == [2, 5] and not any(v[0] < 9.0 < v[1] for v in y.bad_intervals)


def test_merge_runs_vectorized():
    s, e = merge_runs(np.array([10, 0, 30, 12]), np.array([15, 5, 40, 20]), gap=0)
    assert s.tolist() == [0, 10, 30] and e.tolist() == [5, 20, 40]
    s, e = merge_runs(np.array([0, 10, 30]), np.array([5, 20, 40]), gap=5)
    assert s.tolist() == [0, 30] and e.tolist() == [20, 40]
