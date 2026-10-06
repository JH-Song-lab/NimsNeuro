"""Virtual channels (Channel editor), joined time pieces (Time divider), Events / Epochs / Epoch average
blocks, the divider editor windows and the new scopes (offscreen GUI)."""
import dataclasses
import os
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QDropEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from nims.core import load_plugins
from nims.core.channel_expr import parse_items, split_top
from nims.core.registry import PROCESSORS
from nims.core.warnings import collect
from nims.data import DataObject, EpochedData, EventData, SignalData
from nims.graph import model as M
from nims.graph.engine import Engine

APP = QApplication.instance() or QApplication([])
load_plugins()

from nims.gui.main_window import MainWindow  # noqa: E402  (needs the QApplication)
from nims.gui.scopes import SCOPES, load_scopes  # noqa: E402

load_scopes()
FS = 1000.0
CD, TD = "Channel editor", "Time divider"


def sig(n_ch=8, n=5000, t0=0.0, **kw):
    data = np.arange(n_ch)[:, None] * 1000.0 + np.arange(n)[None, :] / n  # row r → values r*1000 + …
    return SignalData(data=data, fs=FS, channels=list(range(1, n_ch + 1)), t0=t0, **kw)


def run(name, inputs, **params):
    spec = PROCESSORS[name]
    return spec.run(spec.params_cls(**params), inputs)


def expect_error(fn, *fragments):
    try:
        fn()
    except ValueError as e:
        for f in fragments:
            assert f in str(e), (f, str(e))
        return
    raise AssertionError("ValueError expected")


def pump(cond=lambda: False, timeout=5.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        APP.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    APP.processEvents()
    return bool(cond())


# --- channel expressions -----------------------------------------------------------------
def test_split_and_parse_items():
    assert split_top("mean(ch1, ch2), 3; 4", ",") == ["mean(ch1, ch2)", "3; 4"]
    items = parse_items("1-4, 20,18, A-001, ch1-ch2, Diff = ch3 - ch4, mean(ch1:ch8), {Ref}*2")
    assert [i.ids for i in items[:4]] == [[1, 2, 3, 4], [20], [18], ["A-001"]]
    assert [i.virtual for i in items] == [False] * 4 + [True] * 4
    assert items[5].name == "Diff" and items[6].ranges == [(1, 8)] and items[7].refs == ["Ref"]
    for bad, frag in [("mean(1-8)", "uses no channel"), ("ch1 ** 2", "only + - * /"),
                      ("foo(ch1)", "unknown function"), ("ch1:ch4", "inside a function"), ("5-", "cannot read")]:
        expect_error(lambda b=bad: parse_items(b, "here"), "here", frag)


def test_channel_divider_virtual_channels():
    x = sig(bad_channels=[3])
    out = run(CD, {"in": x}, groups="1-2, ch1-ch2, Diff=ch3-ch4, mean(ch1:ch4); 8-6, (ch5+ch6)/2, 2*{2}")
    a, b = out["out1"], out["out2"]
    assert a.channels == [1, 2, 9, 10, 11] and a.channel_names == ["", "", "ch1-ch2", "Diff", "mean(ch1:ch4)"]
    assert np.allclose(a.data[2], x.data[0] - x.data[1]) and np.allclose(a.data[3], -1000.0)
    assert np.allclose(a.data[4], x.data[:4].mean(axis=0))
    assert a.bad_channels == [10, 11]  # read bad channel 3
    assert b.channels == [8, 7, 6, 12, 13] and np.allclose(b.data[3], (x.data[4] + x.data[5]) / 2)
    assert np.allclose(b.data[4], 2 * x.data[1])
    assert a.history[-1]["channels"] == [1, 2, "ch1-ch2", "Diff", "mean(ch1:ch4)"]
    r = run(CD, {"in": x}, groups="ch1-ch2, 5", renumber=True)["out1"]
    assert r.channels == [1, 2] and r.channel_names == ["ch1-ch2", "5"]
    # integer input data: virtual channels make the output float
    xi = SignalData(data=np.arange(20, dtype=np.int16).reshape(2, 10), fs=FS, channels=[1, 2])
    y = run(CD, {"in": xi}, groups="1, ch2-ch1")["out1"]
    assert y.data.dtype == np.float32 and np.allclose(y.data[1], 10)
    expect_error(lambda: run(CD, {"in": x}, groups="ch1-ch99"), "output 1", "unknown channel")
    # channels by name
    xn = sig(n_ch=3, channel_names=["Ref", "CA1", "CA3"])
    y = run(CD, {"in": xn}, groups="CA1, {CA3}-{Ref}")["out1"]
    assert y.channels == [2, 4] and np.allclose(y.data[1], 2000.0)


def test_channel_divider_names_per_output_and_block_summary():
    x = sig(n_ch=4, channel_names=["a", "b", "c", "d"])
    out = run(CD, {"in": x}, groups="Ref=3, 1, Diff=ch1-ch2; 3, 2")
    assert out["out1"].channels == [3, 1, 5] and out["out1"].channel_names == ["Ref", "a", "Diff"]
    assert out["out2"].channel_names == ["c", "b"]  # the name only applies in out1
    expect_error(lambda: run(CD, {"in": x}, groups="X=1-2"), "only be given to one channel")
    spec = PROCESSORS[CD]
    p = spec.params_cls(groups="1-8, Ref=9, ch1-ch2; all", rest=True)
    assert spec.describe(p) == [("out1", "1-8, Ref, ch1-ch2"), ("out2", "all channels"), ("out3", "the rest")]
    td = PROCESSORS[TD]
    assert td.describe(td.params_cls(ranges="0-10; 30-end")) == [("out1", "0–10 s"), ("out2", "30 s – end")]
    assert td.describe(td.params_cls(mode="Equal parts", parts=3)) == [("Split", "3 equal parts")]
    # all their parameters live in the editor window: nothing raw on the block
    from nims.core.params import describe as fields
    assert all(f.hidden for f in fields(spec.params_cls)) and all(f.hidden for f in fields(td.params_cls))


def test_old_channel_divider_name_still_loads():
    g = M.Graph()
    n = M.node_from_dict({"type": "processor", "id": "a", "processor": "Channel divider", "title": "Channel divider",
                          "params": {"groups": "1-2; 3"}})
    g.add_node(n)
    assert n.processor == CD and n.title == CD and n.spec is not None and list(n.outputs()) == ["out1", "out2"]
    named = M.node_from_dict({"type": "processor", "id": "b", "processor": "Channel divider", "title": "My split"})
    assert named.processor == CD and named.title == "My split"


def test_time_divider_one_range_per_output():
    x = sig(n_ch=2, n=5000, t0=10.0)
    out = run(TD, {"in": x}, ranges="0-1; 3-end")
    assert [(y.t0, y.n_samples) for y in out.values()] == [(10.0, 1000), (13.0, 2000)]
    assert len(PROCESSORS[TD].outputs_for(PROCESSORS[TD].params_cls(ranges="0-1, 1-2"))) == 2


# --- events / epochs ------------------------------------------------------------------------
def test_events_sources():
    x = sig(n_ch=2, t0=2.0)
    e = run("Events", {"in": x}, times="0.5, 1.0:stim; 1.5:stim\n4.9")["out"]
    assert isinstance(e, EventData) and list(e.times) == [2.5, 3.0, 3.5, 6.9]
    assert e.labels == ["event", "stim", "stim", "event"] and e.label_counts() == {"event": 2, "stim": 2}
    e = run("Events", {"in": None}, times="3, 1:b")["out"]  # no input: absolute, sorted
    assert list(e.times) == [1.0, 3.0] and e.labels == ["b", "event"]
    expect_error(lambda: run("Events", {"in": None}, times="1, x"), 'cannot read "x"')
    e = run("Events", {"in": x}, source="Periodic", interval=1.5, label="tick")["out"]
    assert np.allclose(e.times, [2.0, 3.5, 5.0, 6.5]) and set(e.labels) == {"tick"}
    expect_error(lambda: run("Events", {"in": None}, source="Periodic"), "connect a signal")
    ttl = np.zeros((2, 5000))
    ttl[1, 1000:1100] = 5
    ttl[1, 1150:1160] = 5  # bounce within the min gap
    ttl[1, 3000:3100] = 5
    y = SignalData(data=ttl, fs=FS, channels=[1, 2], channel_names=["x", "TTL"])
    e = run("Events", {"in": y}, source="Threshold", channel="TTL", min_gap=0.5)["out"]
    assert np.allclose(e.times, [1.0, 3.0])
    e = run("Events", {"in": y}, source="Threshold", channel="2", edge="falling", threshold="2.5")["out"]
    assert np.allclose(e.times, [1.1, 1.16, 3.1])
    expect_error(lambda: run("Events", {"in": y}, source="Threshold", channel="9"), "unknown channel")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ev.csv")
        with open(path, "w") as f:
            f.write("time,label\n0.1,a\n0.7\n")
        e = run("Events", {"in": None}, source="File", path=path)["out"]
        assert list(e.times) == [0.1, 0.7] and e.labels == ["a", "event"]
        e.save(os.path.join(tmp, "ev.npz"))
        back = DataObject.load(os.path.join(tmp, "ev.npz"))
        assert isinstance(back, EventData) and back.labels == e.labels and np.allclose(back.times, e.times)


def test_epochs_and_average():
    x = sig(n_ch=3, t0=2.0, bad_intervals=[[3.0, 3.05]], bad_channels=[2])
    ev = EventData(times=[2.5, 3.0, 3.5, 6.9, 2.05], labels=["a", "b", "b", "a", "a"])
    with collect() as w:
        E = run("Epochs", {"in": x, "events": ev}, before=0.1, after=0.2)["out"]
    assert isinstance(E, EpochedData) and E.data.shape == (2, 3, 300)
    assert list(E.epoch_onsets) == [2.5, 3.5] and E.epoch_labels == ["a", "b"] and E.t_pre == 0.1
    assert any("do not fit" in m for m in w.messages) and any("bad interval" in m for m in w.messages)
    assert np.array_equal(E.data[0], x.data[:, 400:700]) and E.bad_channels == [2]
    assert np.isclose(E.epoch_time()[0], -0.1)
    E = run("Epochs", {"in": x, "events": ev}, before=0.1, after=0.2, labels="b", reject_bad=False,
            baseline="mean before onset")["out"]
    assert E.epoch_labels == ["b", "b"] and np.allclose(E.data[:, :, :100].mean(axis=2), 0)
    expect_error(lambda: run("Epochs", {"in": x, "events": ev}, labels="zzz"), "no events with labels", "a, b")
    F = run("Epochs", {"in": x, "events": None}, length=1.0, step=0.5, reject_bad=False)["out"]
    assert F.n_epochs == 9 and F.t_pre == 0 and np.isclose(F.epoch_onsets[1], 2.5)
    avg = run("Epoch average", {"in": E}, labels="b")["out"]
    assert isinstance(avg, SignalData) and avg.t0 == -0.1 and avg.n_samples == 300
    assert np.allclose(avg.data, E.data.mean(axis=0))
    expect_error(lambda: run("Epoch average", {"in": E}, labels="a"), "no epochs")


def test_events_epochs_in_graph():
    g = M.Graph()
    d = g.add_node(M.DataNode())
    d.data = sig(n_ch=2)
    ev = g.add_node(M.ProcessorNode("Events", {"source": "Periodic", "interval": 1.0, "start": 0.5}))
    ep = g.add_node(M.ProcessorNode("Epochs", {"before": 0.2, "after": 0.3}))
    av = g.add_node(M.ProcessorNode("Epoch average"))
    ram = g.add_node(M.SinkNode("ram"))
    g.connect(d, "out", ev, "in")
    g.connect(d, "out", ep, "in")
    g.connect(ev, "out", ep, "events")
    g.connect(ep, "out", av, "in")
    g.connect(av, "out", ram, "in")
    assert Engine(log=lambda *_: None).run(g) == []
    assert ram.result.n_samples == 500 and ram.result.t0 == -0.2
    assert "events" in ep.inputs() and "in" in ev.inputs()


# --- GUI -------------------------------------------------------------------------------------
def _window(tmp, n_ch=6):
    p = os.path.join(tmp, "raw.npz")
    sig(n_ch=n_ch).save(p)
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


def test_channel_divider_window():
    with tempfile.TemporaryDirectory() as tmp:
        w, data = _window(tmp)
        node = w.add_processor(CD, QPointF(200, 0))
        w.graph.connect(data, "out", node, "in")
        assert w._has_editor_window(node)
        item = w.scene.node_items[node.id]
        panel = item.param_panel
        assert panel is not None and panel.edit_button is not None and not panel.editors  # summary + Edit only
        assert "all channels" in panel.summary.text()
        panel.edit_button.click()  # same as a double-click
        win = w._viewer_windows[node.id]
        try:
            assert pump(lambda: win.chan_list.count() == 6)
            assert win.table.row_count() == 6  # "all" is shown channel by channel
            win.select_inputs([1, 2, 3])
            win.new_output()
            assert node.params.groups == "1-6; 1-3" and list(node.outputs()) == ["out1", "out2"]
            assert win.current == 1 and win.table.row_count() == 3
            win.select_inputs([2, 5])
            win.add_selected()  # 2 is already there: only 5 is added
            assert node.params.groups == "1-6; 1-3, 5" and "Already in out2: 2" in win.message.text()
            win.a_combo.setCurrentIndex(3)
            win.b_combo.setCurrentIndex(4)
            win.add_virtual()
            assert node.params.groups.endswith("1-3, 5, ch4-ch5")
            win.select_inputs([1, 2, 3, 4])
            win.add_mean()
            assert node.params.groups.endswith("ch4-ch5, mean(ch1:ch4)")
            assert "ƒ" in win.table.text(5, 2) and win.table.text(0, 0) == "≡"
            win.select_rows([3])  # channel 5 to the top with ▲: the selection follows it every time
            win.move_channels(-1)
            assert win.selected_rows() == [2]
            pump(timeout=0.3)  # the Live refresh after the change must not drop the selection
            assert win.selected_rows() == [2]
            win.move_channels(-1)
            QTest.keyClick(win.table, Qt.Key_Up, Qt.AltModifier)  # Alt+↑ = ▲
            assert node.params.groups.startswith("1-6; 5, 1-3") and win.selected_rows() == [0]
            pump(timeout=0.3)
            assert win.selected_rows() == [0]
            # drag and drop: rows 1 and 2 (channels 1, 2) dropped at the end; they stay selected
            win.select_rows([1, 2])
            rect = win.table.visualItemRect(win.table.topLevelItem(5))
            drop = QDropEvent(QPointF(rect.center().x(), rect.bottom() - 1), Qt.MoveAction,
                              win.table.mimeData(win.table.selectedItems()), Qt.LeftButton, Qt.NoModifier)
            win.table.dropEvent(drop)  # dropped below the last row
            assert pump(lambda: node.params.groups == "1-6; 5, 3, ch4-ch5, mean(ch1:ch4), 1, 2")
            assert win.selected_rows() == [4, 5]
            win.table.move_rows([4, 5], 1)  # and back
            assert pump(lambda: node.params.groups == "1-6; 5, 1-3, ch4-ch5, mean(ch1:ch4)")
            assert win.selected_rows() == [1, 2]
            win.set_name(0, "Ref,1")  # forbidden characters are removed
            assert node.params.groups.startswith("1-6; Ref1=5, 1-3")
            win.table.topLevelItem(1).setText(3, "CA1")  # typed in the Name cell
            assert pump(lambda: "CA1=1" in node.params.groups)
            win.select_rows([2, 3])
            win.remove_channels()
            assert node.params.groups == "1-6; Ref1=5, CA1=1, ch4-ch5, mean(ch1:ch4)"
            win.move_output(-1)
            assert node.params.groups.startswith("Ref1=5") and win.current == 0
            win.rest_box.setChecked(True)
            assert node.params.rest and len(node.outputs()) == 3
            assert win.out_list.item(2).text().endswith("the rest")
            # the block face follows
            pump(timeout=0.2)
            assert "out1" in panel.summary.text() and "Ref1" in panel.summary.text()
            # edited elsewhere → the window follows
            node.set_params(dataclasses.replace(node.params, groups="2; 3"))
            assert pump(lambda: [len(o) for o in win.outputs] == [1, 1])
            win.remove_output()
            assert node.params.groups == "3"
            win.remove_output()  # the last output cannot be removed
            assert node.params.groups == "3" and "at least one output" in win.message.text()
        finally:
            _close(w, win)


def test_time_divider_window():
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


def test_scopes_for_epochs_and_events():
    names = {s.name for s in SCOPES}
    assert "Epochs (overlay + average)" in names and "Event raster" in names
    ev = EventData(times=[0.5, 1.5, 2.5], labels=["a", "b", "a"])
    E = run("Epochs", {"in": sig(n_ch=2), "events": ev}, before=0.1, after=0.2)["out"]
    scope = next(s for s in SCOPES if s.name.startswith("Epochs")).factory(E, "t", None)
    scope.label_combo.setCurrentText("a")
    assert scope.epoch_rows() == [0, 2]
    scope.image_box.setChecked(True)
    scope.update_data(E)
    raster = next(s for s in SCOPES if s.name == "Event raster").factory(ev, "t", None)
    assert "3 events" in raster.info.text()
    scope.close()
    raster.close()


def test_combo_popup_is_styled():
    from nims.gui.canvas.items.param_panel import STYLE
    assert "QComboBox QAbstractItemView" in STYLE and "color: #263238" in STYLE
