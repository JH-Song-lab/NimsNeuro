"""Time editor (ranges, equal parts, fixed length, one range per output, annotations) and Set start time,
and the Time editor window."""
import os
import tempfile

import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.warnings import collect
from nims.framework.datatype import EventData, SignalData
from nims.framework.graph.engine import Engine
from nims.framework.graph.model import DataNode, Graph, ProcessorNode, SinkNode

load_plugins()
FS = 1000.0
CD = "Channel editor"
TD = "Time editor"


def sig(n_ch=20, n=5000, t0=0.0):
    data = np.arange(n_ch)[:, None] * 1000.0 + np.arange(n)[None, :] / n  # row r → values r*1000 + …
    return SignalData(data=data.astype(np.float64), fs=FS, channels=list(range(1, n_ch + 1)), t0=t0)


def run_block(name, data, **params):
    spec = PROCESSORS[name]
    return spec.run(spec.params_cls(**params), {"in": data})


def expect_error(fn, *fragments):
    try:
        fn()
    except ValueError as e:
        for f in fragments:
            assert f in str(e), (f, str(e))
        return str(e)
    raise AssertionError("ValueError expected")


def pipeline(name, data, **params):
    g = Graph()
    d = g.add_node(DataNode())
    d.data = data
    b = g.add_node(ProcessorNode(name, params))
    g.connect(d, "out", b, "in")
    return g, d, b


# --- Time editor ------------------------------------------------------------------
def test_time_editor_ports_follow_params():
    spec = PROCESSORS[TD]
    assert spec.category == "Data Editor"
    P = spec.params_cls
    assert list(spec.outputs_for(P())) == ["out1"]
    assert len(spec.outputs_for(P(ranges="0-1; 1-2; 3-end"))) == 3
    assert len(spec.outputs_for(P(ranges="0-1, 1-2"))) == 2
    assert len(spec.outputs_for(P(mode="Equal parts", parts=4))) == 4
    assert len(spec.outputs_for(P(mode="Fixed length", parts=3, length=1.0))) == 3
    for bad in [P(ranges=""), P(ranges="0-"), P(ranges="garbage;;"), P(mode="Equal parts", parts=0),
                P(mode="Equal parts", parts=-3), P(mode="Fixed length", parts="x")]:
        assert len(spec.outputs_for(bad)) >= 1
    assert len(spec.outputs_for(P(mode="Equal parts", parts=10 ** 6))) == 256


def test_time_editor_ranges_t0_and_annotations():
    x = sig(n_ch=3, n=5000, t0=100.0)   # 5 s starting at absolute 100 s
    x.bad_intervals = [[100.5, 101.2], [103.9, 104.1], [104.8, 106.0]]
    x.bad_channels = [2]
    out = run_block(TD, x, ranges="0-1; 1-2.5; 3.5-end")
    a, b, c = out["out1"], out["out2"], out["out3"]
    assert (a.t0, a.n_samples) == (100.0, 1000) and (b.t0, b.n_samples) == (101.0, 1500)
    assert c.t0 == 103.5 and c.n_samples == 1500
    assert np.array_equal(b.data, x.data[:, 1000:2500])
    assert np.allclose(b.time()[0], 101.0) and np.allclose(c.time()[-1], x.time()[-1])
    assert a.bad_intervals == [[100.5, 101.0]]
    assert b.bad_intervals == [[101.0, 101.2]]
    assert c.bad_intervals == [[103.9, 104.1], [104.8, 105.0]]
    assert all(y.bad_channels == [2] and y.channels == x.channels for y in out.values())
    assert c.history[-1]["op"] == TD and c.history[-1]["t_start"] == 3.5
    # empty end means "end"
    assert run_block(TD, x, ranges="4-")["out1"].n_samples == 1000


def test_time_editor_equal_parts_and_fixed_length():
    x = sig(n_ch=2, n=5000, t0=10.0)
    out = run_block(TD, x, mode="Equal parts", parts=3)
    lens = [out[f"out{i}"].n_samples for i in (1, 2, 3)]
    assert sum(lens) == 5000 and max(lens) - min(lens) <= 1
    assert np.array_equal(np.concatenate([out[f"out{i}"].data for i in (1, 2, 3)], axis=1), x.data)
    assert out["out2"].t0 == 10.0 + lens[0] / FS
    with collect() as w:
        out = run_block(TD, x, mode="Fixed length", parts=2, length=2.0)
    assert [y.n_samples for y in out.values()] == [2000, 2000] and out["out2"].t0 == 12.0
    assert any("not in any segment" in m for m in w.messages)
    with collect() as w:
        out = run_block(TD, x, mode="Fixed length", parts=3, length=2.0)
    assert out["out3"].n_samples == 1000 and any("shortened" in m for m in w.messages)
    expect_error(lambda: run_block(TD, x, mode="Fixed length", parts=4, length=2.0),
                 "segment 4", "at most 3 parts")
    expect_error(lambda: run_block(TD, x, mode="Fixed length", parts=1, length=0.0), "shorter than one sample")
    expect_error(lambda: run_block(TD, sig(n=3), mode="Equal parts", parts=5), "3 samples into 5 parts")


def test_time_editor_errors_and_clipping():
    x = sig(n_ch=2, n=5000)
    with collect() as w:
        y = run_block(TD, x, ranges="4-10")["out1"]
    assert y.n_samples == 1000 and any("clipped" in m for m in w.messages)
    expect_error(lambda: run_block(TD, x, ranges="6-8"), "range 1", "starts after the end")
    expect_error(lambda: run_block(TD, x, ranges="0-1; 2-1"), "range 2", "empty")
    expect_error(lambda: run_block(TD, x, ranges="0-1; abc"), 'cannot read range 2 "abc"')
    expect_error(lambda: run_block(TD, x, ranges=""), "no ranges")
    expect_error(lambda: run_block(TD, x, ranges="0-0.0001"), "shorter than one sample")
    expect_error(lambda: run_block(TD, x, mode="Bogus"), "unknown mode")


def test_time_editor_in_graph_outputs_change_and_unconnected_ignored():
    x = sig(n_ch=2, n=5000, t0=2.0)
    g, d, td = pipeline(TD, x, ranges="0-1; 1-2; 2-3")
    rams = [g.add_node(SinkNode("ram")) for _ in range(3)]
    for i, r in enumerate(rams):
        g.connect(td, f"out{i + 1}", r, "in")
    eng = Engine(log=lambda *_: None)
    assert eng.run(g) == []
    assert [r.result.t0 for r in rams] == [2.0, 3.0, 4.0]
    td.set_params(PROCESSORS[TD].params_cls(mode="Equal parts", parts=2))
    assert list(td.outputs()) == ["out1", "out2"] and len(g.output_links(td)) == 2
    assert eng.run(g, rams[:2]) == []
    assert [r.result.n_samples for r in rams[:2]] == [2500, 2500] and rams[1].result.t0 == 4.5
    # only one output connected: the other segment is simply not used downstream
    g.disconnect(g.output_links(td, "out1")[0])
    assert eng.run(g, [rams[1]]) == [] and rams[1].result.t0 == 4.5
    td.set_params(PROCESSORS[TD].params_cls(ranges="0-1; 9-10"))
    errs = eng.run(g, [rams[1]])
    assert errs and "starts after the end" in str(errs[0])


# --- Set start time --------------------------------------------------------------------
def test_set_start_time_moves_t0_events_and_bad_intervals():
    x = sig(n_ch=3, n=4000, t0=1609.45)
    x.events = EventData([1610.0, 1611.5], labels=["touch", "touch"])
    x.bad_intervals = [[1609.5, 1609.75]]
    x.bad_channels = [2]
    y = run_block("Set start time", x)["out"]
    assert y.t0 == 0.0 and np.array_equal(y.data, x.data) and y.fs == x.fs
    assert np.allclose(y.events.times, [0.55, 2.05]) and y.events.labels == ["touch", "touch"]
    assert np.allclose(y.bad_intervals, [[0.05, 0.3]]) and y.bad_channels == [2]
    assert y.history[-1]["op"] == "Set start time" and abs(y.history[-1]["shift_s"] + 1609.45) < 1e-9
    assert x.t0 == 1609.45 and np.allclose(x.events.times, [1610.0, 1611.5])  # input untouched
    z = run_block("Set start time", y, start=10.0)["out"]
    assert z.t0 == 10.0 and np.allclose(z.events.times, [10.55, 12.05]) and np.allclose(z.bad_intervals, [[10.05, 10.3]])
import os
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import numpy as np
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QApplication

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.warnings import collect
from nims.framework.datatype import SignalData
from nims.framework.graph import model as M
from nims.framework.graph.engine import Engine

APP = QApplication.instance() or QApplication([])
load_plugins()

from nims.framework.gui.main_window import MainWindow  # noqa: E402  (needs the QApplication)
from nims.framework.gui.views import load_views  # noqa: E402

load_views()
FS = 1000.0
CD, TD = "Channel editor", "Time editor"


def sig8(n_ch=8, n=5000, t0=0.0, **kw):
    data = np.arange(n_ch)[:, None] * 1000.0 + np.arange(n)[None, :] / n  # row r → values r*1000 + …
    return SignalData(data=data, fs=FS, channels=list(range(1, n_ch + 1)), t0=t0, **kw)


def run(name, inputs, **params):
    spec = PROCESSORS[name]
    return spec.run(spec.params_cls(**params), inputs)


def pump(cond=lambda: False, timeout=5.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        APP.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    APP.processEvents()
    return bool(cond())


def test_time_editor_one_range_per_output():
    x = sig8(n_ch=2, n=5000, t0=10.0)
    out = run(TD, {"in": x}, ranges="0-1; 3-end")
    assert [(y.t0, y.n_samples) for y in out.values()] == [(10.0, 1000), (13.0, 2000)]
    assert len(PROCESSORS[TD].outputs_for(PROCESSORS[TD].params_cls(ranges="0-1, 1-2"))) == 2


# --- GUI -------------------------------------------------------------------------------------
def _window(tmp, n_ch=6):
    p = os.path.join(tmp, "raw.npz")
    sig8(n_ch=n_ch).save(p)
    w = MainWindow()
    w.resize(1200, 800)
    w.show()
    w.add_data_files([p], QPointF(0, 0))
    data = next(n for n in w.graph.nodes.values() if isinstance(n, M.DataNode))
    return w, data


def _close(w, *windows):
    for x in windows:
        x.close()
    w.dirty = False
    w.live.wait(5000)
    w.close()
    pump(timeout=0.05)


def test_time_editor_window():
    with tempfile.TemporaryDirectory() as tmp:
        w, data = _window(tmp, n_ch=2)  # 5 s recording
        node = w.add_processor(TD, QPointF(200, 0))
        w.graph.connect(data, "out", node, "in")
        w.on_double_click(node)
        win = w._viewer_windows[node.id]
        try:
            assert pump(lambda: win.input is not None and win.rows and win.rows[0].start.maximum() == 5.0)
            assert win.rows[0].to_end.isChecked() and len(win.regions) == 1
            win.split_evenly(2)
            assert node.params.ranges == "0-2.5; 2.5-end" and len(win.rows) == 2 and len(win.regions) == 2
            win.rows[0].end.setValue(2.0)  # typed in the End box
            assert node.params.ranges == "0-2; 2.5-end"
            assert win.rows[0].length.text() == "2 s" and win.regions[0].getRegion() == (0.0, 2.0)
            win.rows[1].to_end.setChecked(False)
            win.rows[1].end.setValue(4.0)
            assert node.params.ranges == "0-2; 2.5-4"
            win.rows[1].start.setValue(4.5)  # start after end: the end moves along
            assert node.params.ranges.startswith("0-2; 4.5-4.5")
            win.add_output()
            assert len(node.outputs()) == 3
            # dragging a bar: numbers follow while dragging, the block when the drag ends
            r = win.regions[0]
            r.setRegion((1.0, 3.0))
            assert win.rows[0].start.value() == 1.0 and node.params.ranges.startswith("0-2;")
            r.sigRegionChangeFinished.emit(r)
            assert pump(lambda: node.params.ranges.startswith("1-3;"))
            r = win.regions[0]
            r.setRegion((1.0, 5.0))  # dragged to the end of the recording
            r.sigRegionChangeFinished.emit(r)
            assert pump(lambda: node.params.ranges.startswith("1-end;"))
            win.remove_output(0)
            assert len(node.outputs()) == 2
            win.mode_buttons["Equal parts"].setChecked(True)
            assert node.params.mode == "Equal parts" and not win.ranges_box.isEnabled()
            win.parts_spin.setValue(3)
            assert len(node.outputs()) == 3 and len(win.regions) == 3 and not win.regions[0].movable
            assert "out3" in win.message.text()
            panel = w.scene.node_items[node.id].param_panel
            pump(timeout=0.2)
            assert "3 equal parts" in panel.summary.text()
        finally:
            _close(w, win)


# --- a recording still in its file (large recordings) -------------------------------------------------------
def test_time_editor_passes_parts_of_a_recording_in_its_file_unread():
    import dataclasses
    from nims.framework.datatype.lazy import FileArray
    from tests.helpers.in_file import in_file
    x = sig(n_ch=4, n=8000, t0=2.0)
    x = dataclasses.replace(x, data=x.data.astype(np.float32))
    params = dict(ranges="0.5-2; 3-end")
    whole = run_block("Time editor", x, **params)
    with in_file(x) as y:
        parts = run_block("Time editor", y, **params)
        for port in whole:
            assert isinstance(parts[port].data, FileArray)
            np.testing.assert_array_equal(np.asarray(parts[port].data), whole[port].data)
            assert parts[port].t0 == whole[port].t0


def test_time_editor_events_go_to_their_segment_cut_to_its_edges():
    """Events are cut to the signal like bad intervals: an event running over a segment edge starts / ends at the
    edge (warning), point events belong to [start, end) of their segment, events outside the recording go."""
    x = sig(n_ch=1, n=4000, t0=10.0)  # 10 .. 14 s
    x.events = EventData([9.0, 10.0, 10.5, 10.9, 11.0, 12.5, 13.5],
                         durations=[0.0, 0.0, 0.0, 0.3, 0.0, 1.0, 0.0],
                         kinds=["", "TTL", "TTL", "trial", "TTL", "trial", "TTL"],
                         labels=["early", "a", "b", "t1", "c", "t2", "d"])
    with collect() as w:
        out = run_block(TD, x, ranges="0-1; 1-3; 3-end")
    one, two, three = out["out1"].events, out["out2"].events, out["out3"].events
    assert list(one.times) == [10.0, 10.5, 10.9] and one.labels == ["a", "b", "t1"]
    assert np.allclose(one.durations, [0.0, 0.0, 0.1])  # t1 10.9–11.2 cut at 11 s
    assert np.allclose(two.times, [11.0, 11.0, 12.5]) and two.labels == ["t1", "c", "t2"]
    assert np.allclose(two.durations, [0.2, 0.0, 0.5])  # t1 starts at the edge now; t2 cut at 13 s
    assert two.kinds == ["trial", "TTL", "trial"]
    assert np.allclose(three.times, [13.0, 13.5]) and three.labels == ["t2", "d"] and np.allclose(three.durations, [0.5, 0])
    assert any("cut to the segment" in m and "out1: 1" in m and "out2: 2" in m and "out3: 1" in m for m in w.messages)
    assert any("1 event(s) outside the recording" in m for m in w.messages)
    assert x.events.n_events == 7 and x.events.times[3] == 10.9  # input untouched
