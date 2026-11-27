"""Channel editor: groups, order, renaming, virtual channels (A−B, mean), outputs that follow the groups,
and its editor window."""
import os
import tempfile

import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.warnings import collect
from nims.framework.datatype import EventData, SignalData
from nims.framework.graph.engine import Engine
from nims.framework.graph.model import DataNode, Graph, ProcessorNode, SinkNode
from nims.framework.graph.serialize import Workspace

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


def row_ids(y):
    return [int(round(v // 1000)) + 1 for v in y.data[:, 0]]  # original channel id of each row


# --- Channel editor ---------------------------------------------------------------
def test_channel_divider_registered_and_ports_follow_groups():
    spec = PROCESSORS[CD]
    assert spec.category == "Data Editor"
    P = spec.params_cls
    assert list(spec.outputs_for(P())) == ["out1"]
    assert list(spec.outputs_for(P(groups="1-8; 9-16; 20,18,19"))) == ["out1", "out2", "out3"]
    assert list(spec.outputs_for(P(groups="1-8; 9-16", rest=True))) == ["out1", "out2", "out3"]
    # half-typed / garbage text never raises and keeps a sensible port count
    for text in ["", ";", "1-8; 9-", "1-8;;", "abc", "1-8; x-y; 3", None]:
        outs = spec.outputs_for(P(groups=text))
        assert len(outs) >= 1
    assert len(spec.outputs_for(P(groups="1-8; 9-"))) == 2
    assert len(spec.outputs_for(P(groups=""))) == 1


def test_channel_divider_groups_order_and_copy():
    x = sig()
    out = run_block(CD, x, groups="1-8; 9-16; 20,18,19; 3")
    assert list(out) == ["out1", "out2", "out3", "out4"]
    assert out["out1"].channels == list(range(1, 9)) and row_ids(out["out1"]) == list(range(1, 9))
    assert out["out2"].channels == list(range(9, 17))
    assert out["out3"].channels == [20, 18, 19] and row_ids(out["out3"]) == [20, 18, 19]
    assert out["out4"].channels == [3]  # channel 3 copied into two outputs
    assert out["out1"].history[-1]["op"] == CD and out["out3"].history[-1]["channels"] == [20, 18, 19]
    assert out["out1"].t0 == x.t0 and out["out1"].n_samples == x.n_samples
    all_ = run_block(CD, x)["out1"]
    assert all_.channels == x.channels and np.array_equal(all_.data, x.data)


def test_channel_divider_rename_renumber_rest_and_bad_channels():
    x = sig(n_ch=6)
    x.channel_names = [f"e{i}" for i in range(1, 7)]
    x.bad_channels = [2, 5]
    x.bad_intervals = [[1.0, 1.5]]
    out = run_block(CD, x, groups="5,2; 3", rename="2=Ref, 3=CA1a", renumber=True, rest=True)
    a, b, rest = out["out1"], out["out2"], out["out3"]
    assert a.channels == [1, 2] and row_ids(a) == [5, 2]
    assert a.channel_names == ["e5", "Ref"]
    assert a.bad_channels == [1, 2]            # 5→1 and 2→2, both bad
    assert b.channels == [1] and b.channel_names == ["CA1a"] and b.bad_channels == []
    assert rest.channels == [1, 2, 3] and row_ids(rest) == [1, 4, 6] and rest.bad_channels == []
    for y in out.values():
        assert y.bad_intervals == [[1.0, 1.5]]
    # no renumbering: ids and bad marks unchanged; unnamed input gets names only where renamed
    y = run_block(CD, sig(n_ch=6), groups="2,1", rename="1=Ref")["out1"]
    assert y.channels == [2, 1] and y.channel_names == ["", "Ref"]
    assert y.channel_label(1) == "1 (Ref)"
    # renumbering keeps the original id as name when there is none
    y = run_block(CD, sig(n_ch=6), groups="6,4", renumber=True)["out1"]
    assert y.channels == [1, 2] and y.channel_names == ["6", "4"] and y.channel_label(0) == "1 (6)"


def test_channel_divider_errors_and_warnings():
    x = sig(n_ch=8)
    expect_error(lambda: run_block(CD, x, groups="1-4; 7-10"), "unknown channel ids", "output 2", "9, 10")
    expect_error(lambda: run_block(CD, x, groups="1-4; 5-"), "output 2", 'cannot read "5-"')
    expect_error(lambda: run_block(CD, x, rename="1Ref"), 'rename entry "1Ref"')
    expect_error(lambda: run_block(CD, x, rename="42=X"), "unknown channel ids", "42")
    expect_error(lambda: run_block(CD, x, groups="1,1,2"), "appear twice", "[1]")
    assert run_block(CD, x, groups="1,1,2", renumber=True)["out1"].channels == [1, 2, 3]
    with collect() as w:
        out = run_block(CD, x, groups="all", rest=True)
    assert out["out2"].n_channels == 0 and any("rest output" in m for m in w.messages)


def test_channel_divider_in_graph_outputs_change_and_unconnected_ignored():
    g, d, cd = pipeline(CD, sig(), groups="1-4; 5-8; 9-12")
    assert list(cd.outputs()) == ["out1", "out2", "out3"]
    ram = g.add_node(SinkNode("ram"))
    g.connect(cd, "out2", ram, "in")  # out1 and out3 unconnected → dropped
    eng = Engine(log=lambda *_: None)
    assert eng.run(g) == []
    assert ram.result.channels == [5, 6, 7, 8]
    # fewer groups: the link from a vanished port is removed; the remaining one updates
    ram3 = g.add_node(SinkNode("ram"))
    g.connect(cd, "out3", ram3, "in")
    cd.set_params(PROCESSORS[CD].params_cls(groups="1-4; 16,15"))
    assert list(cd.outputs()) == ["out1", "out2"] and len(g.output_links(cd)) == 1
    assert eng.run(g, [ram]) == []
    assert ram.result.channels == [16, 15]
    # parse errors surface as a block error with the message
    cd.set_params(PROCESSORS[CD].params_cls(groups="1-4; 99"))
    errs = eng.run(g, [ram])
    assert errs and "unknown channel ids" in str(errs[0]) and "99" in str(errs[0])


def test_channel_divider_workspace_roundtrip():
    g, d, cd = pipeline(CD, sig(), groups="1-2; 3-4; 5", renumber=True)
    ram = g.add_node(SinkNode("ram"))
    g.connect(cd, "out3", ram, "in")
    with tempfile.TemporaryDirectory() as tmp:
        ws = Workspace(g, os.path.join(tmp, "w.nimsws"))
        ws.save()
        g2 = Workspace.load(ws.path).graph
    n = [n for n in g2.nodes.values() if isinstance(n, ProcessorNode)][0]
    assert list(n.outputs()) == ["out1", "out2", "out3"] and n.params.renumber is True
    assert [l.src_port for l in g2.output_links(n)] == ["out3"]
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

from nims.framework.core import load_plugins
from nims.modlib.internal.channels.channel_expr import parse_items, split_top
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.warnings import collect
from nims.framework.datatype import EventData, SignalData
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
    x = sig8(bad_channels=[3])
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
    xn = sig8(n_ch=3, channel_names=["Ref", "CA1", "CA3"])
    y = run(CD, {"in": xn}, groups="CA1, {CA3}-{Ref}")["out1"]
    assert y.channels == [2, 4] and np.allclose(y.data[1], 2000.0)


def test_channel_divider_names_per_output_and_block_summary():
    x = sig8(n_ch=4, channel_names=["a", "b", "c", "d"])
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
    from nims.framework.core.params import describe as fields
    assert all(f.hidden for f in fields(spec.params_cls)) and all(f.hidden for f in fields(td.params_cls))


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


# --- a recording still in its file (large recordings) -------------------------------------------------------
def test_channel_editor_on_a_recording_in_its_file():
    from nims.framework.datatype.lazy import FileArray
    from tests.helpers.in_file import in_file
    x = sig(n_ch=10, n=6000)
    x = dataclasses.replace(x, data=x.data.astype(np.float32))
    params = dict(groups="8, 2-4; 1, ch3-ch5, mean(ch1:ch10); 6", rest=True)
    whole = run_block("Channel editor", x, **params)
    with in_file(x, piece_bytes=10 * 4 * 1000) as y:
        pieces = run_block("Channel editor", y, **params)
        assert isinstance(pieces["out1"].data, FileArray)          # real channels only: nothing read
        assert isinstance(pieces["out2"].data, np.ndarray)         # virtual channels: computed
        for port in whole:
            np.testing.assert_array_equal(np.asarray(pieces[port].data), whole[port].data, err_msg=port)
            assert pieces[port].channels == whole[port].channels


def test_channel_events_follow_their_channel_and_common_events_go_everywhere():
    x = sig(n_ch=6)
    x.events = EventData([0.5, 1.0, 1.5, 2.0, 2.5], labels=["trig", "stim", "stim", "stim", "key"],
                         channels=[None, 2, 5, 6, None])
    with collect() as w:
        out = run_block(CD, x, groups="5,2,2; 1", renumber=True)  # channel 2 twice, channel 6 in no output
    a, b = out["out1"].events, out["out2"].events
    assert out["out1"].channels == [1, 2, 3]
    assert list(a.times) == [0.5, 1.0, 1.0, 1.5, 2.5] and a.labels == ["trig", "stim", "stim", "stim", "key"]
    assert a.event_channels == [None, 2, 3, 1, None]  # 2 → 2 and 3 (copied), 5 → 1
    assert list(b.times) == [0.5, 2.5] and b.event_channels == [None, None]  # channel 1 has no own events
    assert any("1 event(s) of channels in no output" in m for m in w.messages)
    keep = run_block(CD, x, groups="2,5,6")["out1"].events  # ids kept
    assert keep.event_channels == [None, 2, 5, 6, None]
