"""GUI (offscreen): undo / redo of canvas edits, sticky notes (+ block memo), figure export from
scope and viewer windows. Live values arrive from a worker thread, so tests pump events."""
import dataclasses
import json
import os
import tempfile
import time
from dataclasses import dataclass

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import numpy as np
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QApplication

from nims.core import load_plugins
from nims.core.params import param
from nims.core.registry import processor
from nims.data import SignalData
from nims.graph import grouping
from nims.graph import model as M
from nims.graph.history import History
from nims.graph.serialize import Workspace
from nims.graph.template import group_from_template, template_dict

APP = QApplication.instance() or QApplication([])
load_plugins()

from nims.gui.main_window import MainWindow  # noqa: E402  (needs the QApplication)
from nims.gui.scopes import SCOPES, load_scopes  # noqa: E402
from nims.gui.figures import find_plots, save_figure  # noqa: E402

load_scopes()
FS = 1000.0


@dataclass
class _UGainParams:
    k: float = param(2.0, label="Gain")


@processor("_UndoGain", inputs={"in": SignalData}, outputs={"out": SignalData}, params=_UGainParams,
           category="_test")
def _undo_gain(p, **inputs):
    x = inputs["in"]
    return x.derive(x.data * p.k)


# --- helpers -------------------------------------------------------------------------------
def pump(cond=lambda: False, timeout=5.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        APP.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    APP.processEvents()
    return bool(cond())


def _signal_file(tmp, n_ch=3, n=2000, seed=0):
    p = os.path.join(tmp, f"raw{seed}.npz")
    rng = np.random.default_rng(seed)
    SignalData(data=rng.normal(size=(n_ch, n)).astype(np.float32), fs=FS,
               channels=list(range(1, n_ch + 1))).save(p)
    return p


def _window(tmp):
    w = MainWindow()
    w.resize(1300, 800)
    w.show()
    w.add_data_files([_signal_file(tmp)], QPointF(0, 0))
    w.flush_history()
    d = next(n for n in w.graph.nodes.values() if isinstance(n, M.DataNode))
    return w, d


def _close(w):
    for sw in w.scope_windows():
        sw.close()
    for vw in list(getattr(w, "_viewer_windows", {}).values()):
        vw.close()
    w.dirty = False
    w.live.wait(5000)
    w.close()
    pump(timeout=0.05)


def _step(w):
    """Let the pending undo step be taken (as after a real user action)."""
    w.flush_history()


def _png_ok(path):
    with open(path, "rb") as f:
        head = f.read(8)
    return head == b"\x89PNG\r\n\x1a\n" and os.path.getsize(path) > 500


def _svg_ok(path):
    import xml.etree.ElementTree as ET
    root = ET.parse(path).getroot()
    return root.tag.endswith("svg") and os.path.getsize(path) > 500


# --- undo / redo ---------------------------------------------------------------------------
def test_undo_redo_add_link_delete_and_move():
    with tempfile.TemporaryDirectory() as tmp:
        w, d = _window(tmp)
        try:
            base = w.history.index
            g = w.add_processor("_UndoGain", QPointF(300, 0))
            _step(w)
            w.graph.connect(d, "out", g, "in")
            _step(w)
            assert w.history.index == base + 2 and w.a_undo.isEnabled()
            # undo the link, then the block
            w.undo()
            assert not w.graph.links and g.id in w.graph.nodes
            w.undo()
            assert g.id not in w.graph.nodes and g.id not in w.scene.node_items
            assert w.a_redo.isEnabled()
            w.redo()
            w.redo()
            assert w.graph.nodes.get(g.id) is g  # the same block object comes back
            assert len(w.graph.links) == 1 and len(w.scene.link_items) == 1
            # move = one step
            item = w.scene.node_items[g.id]
            item.setPos(QPointF(520, 140))
            w.scene.moved.emit()
            _step(w)
            assert g.pos == (520, 140)
            w.undo()
            assert g.pos == (300, 0) and w.scene.node_items[g.id].pos() == QPointF(300, 0)
            w.redo()
            assert w.scene.node_items[g.id].pos() == QPointF(520, 140)
            # delete selected block + its link, then undo
            w.scene.clearSelection()
            w.scene.node_items[g.id].setSelected(True)
            w.delete_selected()
            _step(w)
            assert g.id not in w.graph.nodes and not w.graph.links
            w.undo()
            assert w.graph.nodes.get(g.id) is g and len(w.graph.links) == 1
            # a new edit after undo drops the redo branch
            w.add_note(QPointF(0, 400), "x", edit=False)
            _step(w)
            assert not w.history.can_redo
        finally:
            _close(w)


def test_undo_param_change_and_coalescing():
    with tempfile.TemporaryDirectory() as tmp:
        w, d = _window(tmp)
        try:
            g = w.add_processor("_UndoGain", QPointF(300, 0), d)
            _step(w)
            n0 = w.history.index
            # typing in the inline editor: several commits in a row become one step
            panel = w.scene.node_items[g.id].param_panel
            for v in (3.0, 4.0, 5.0):
                panel.editors["k"].setValue(v)
                panel.commit()
                _step(w)
            assert g.params.k == 5.0 and w.history.index == n0 + 1
            # a dialog / editor window change goes through set_params as well
            g.set_params(dataclasses.replace(g.params, k=9.0))
            _step(w)
            assert w.history.index == n0 + 1  # still within the coalescing time: merged
            w.undo()
            assert g.params.k == 2.0
            assert w.scene.node_items[g.id].param_panel.editors["k"].value() == 2.0
            w.redo()
            assert g.params.k == 9.0
            # after a pause, the next edit is its own step
            w.history.states[w.history.index].time -= 10
            g.set_params(dataclasses.replace(g.params, k=1.0))
            _step(w)
            assert w.history.index == n0 + 2
            w.undo()
            assert g.params.k == 9.0
            # rename is a step too
            g.title = "Gain A"
            w.graph.emit("node_changed", node=g)
            _step(w)
            w.undo()
            assert g.title == "_UndoGain"
        finally:
            _close(w)


def test_undo_keeps_loaded_data_results_and_windows():
    with tempfile.TemporaryDirectory() as tmp:
        w, d = _window(tmp)
        try:
            g = w.add_processor("_UndoGain", QPointF(300, 0), d)
            ram = w.add_sink(M.SinkNode.RAM, QPointF(600, 0), g)
            _step(w)
            w.run_targets([ram])
            assert pump(lambda: not w.busy and ram.result is not None, 10)
            assert d.data is None  # released after the run: the RAM block holds the result
            data = d.load()  # loaded again (e.g. by a viewer): undo must keep this object
            sw = w.open_scope(g, next(s for s in SCOPES if s.name.startswith("Traces")), "out")
            assert pump(lambda: sw.updates >= 1)
            for n in (d, g, ram):
                w.scene.node_items[n.id].setSelected(True)
            w.delete_selected()
            _step(w)
            assert not w.graph.nodes
            assert pump(lambda: "deleted" in sw._status.text(), 2)
            w.undo()
            assert w.graph.nodes.get(d.id) is d and d.data is data  # not reloaded from disk
            assert w.graph.nodes.get(ram.id) is ram and ram.result is not None
            assert len(w.graph.links) == 2
            u = sw.updates
            assert pump(lambda: sw.updates > u)  # the scope follows the restored block again
            # changing the gain and undoing leaves the RAM block reusable without recomputing
            g.set_params(dataclasses.replace(g.params, k=7.0))
            _step(w)
            assert ram.state == M.STALE
            w.undo()
            w.run_targets([ram])
            assert pump(lambda: not w.busy, 10)
            assert ram.state == M.DONE
            np.testing.assert_allclose(ram.result.data, data.data * 2.0)
        finally:
            _close(w)


def test_undo_grouping_and_notes_inside_group():
    with tempfile.TemporaryDirectory() as tmp:
        w, d = _window(tmp)
        try:
            g = w.add_processor("_UndoGain", QPointF(300, 0), d)
            ram = w.add_sink(M.SinkNode.RAM, QPointF(600, 0), g)
            note = w.add_note(QPointF(300, 200), "explains the gain", edit=False)
            _step(w)
            grp = grouping.group_nodes(w.graph, {g.id, ram.id}, "G", note_ids={note.id})
            _step(w)
            assert g.graph is grp.inner and note.id in grp.inner.notes and not w.graph.notes
            w.enter_group(grp)
            w.undo()  # the open group disappears: the canvas returns to the workspace
            assert len(w.stack) == 1 and w.scene.graph is w.graph
            assert g.graph is w.graph and ram.graph is w.graph and note.id in w.graph.notes
            assert grp.id not in w.graph.nodes and len(w.graph.links) == 2
            w.redo()
            assert w.graph.nodes.get(grp.id) is grp and g.graph is grp.inner
            assert note.id in grp.inner.notes and len(w.graph.links) == 1
            grouping.ungroup(w.graph, grp)
            _step(w)
            assert g.graph is w.graph and note.id in w.graph.notes
            w.undo()
            assert g.graph is grp.inner and w.graph.nodes.get(grp.id) is grp
        finally:
            _close(w)


def test_history_limit_and_no_steps_for_run_state():
    g = M.Graph()
    h = History(g, limit=5)
    nodes = []
    for i in range(10):
        nodes.append(g.add_node(M.SinkNode("ram", pos=(i, 0))))
        h.record(now=i * 10.0)
    assert len(h.states) == 5 and h.index == 4
    nodes[0].set_state(M.DONE)
    nodes[0].cached_summary = {"x": 1}
    assert not h.record()  # run state is not an edit
    while h.undo():
        pass
    assert len(g.nodes) == 6  # the oldest kept state: 5 steps back from 10 blocks


# --- notes -----------------------------------------------------------------------------------------
def test_note_edit_resize_color_save_load_and_template():
    with tempfile.TemporaryDirectory() as tmp:
        w, d = _window(tmp)
        try:
            note = w.add_note(QPointF(100, 300), edit=False)
            item = w.scene.note_items[note.id]
            item.start_edit()
            item.text.setPlainText("first line\nsecond line")
            item.finish_edit()
            _step(w)
            assert note.text == "first line\nsecond line"
            item.resize_to(320, 180)
            w.set_note_color(note, "blue")
            _step(w)
            assert note.size == (320, 180) and note.color == "blue"
            w.undo()
            assert note.size != (320, 180) and note.color == "yellow" and note.text.startswith("first")
            w.redo()
            # engine / fingerprints never see notes
            assert not any(isinstance(n, M.Note) for n in w.graph.iter_all())
            # block memo: saved with the block, shown in the tooltip
            d.memo = "rat 3, day 2"
            w.graph.emit("node_changed", node=d)
            _step(w)
            assert "rat 3, day 2" in w.scene.node_items[d.id].tooltip_text()
            path = os.path.join(tmp, "ws.nimsws")
            w.ws.save(path)
            with open(path, encoding="utf-8") as f:
                saved = json.load(f)
            assert saved["graph"]["notes"][0]["text"] == "first line\nsecond line"
            ws = Workspace.load(path)
            n2 = next(iter(ws.graph.notes.values()))
            assert (n2.text, n2.size, n2.color, n2.pos) == (note.text, note.size, note.color, note.pos)
            assert next(n for n in ws.graph.nodes.values() if isinstance(n, M.DataNode)).memo == "rat 3, day 2"
            w.dirty = False  # no "save changes?" question (a modal dialog would block the test)
            w.open_workspace(path)
            assert len(w.scene.note_items) == 1 and not w.history.can_undo
            # notes inside a group travel with pipeline templates
            grp = M.GroupNode(title="T")
            grp.inner.add_note(M.Note("inside"))
            copy = group_from_template(json.loads(json.dumps(template_dict(grp))))
            assert [n.text for n in copy.inner.notes.values()] == ["inside"]
            # deleting a selected note
            w.scene.clearSelection()
            nid = next(iter(w.graph.notes))
            w.scene.note_items[nid].setSelected(True)
            w.delete_selected()
            _step(w)
            assert not w.graph.notes and not w.scene.note_items
            w.undo()
            assert nid in w.graph.notes and nid in w.scene.note_items
        finally:
            _close(w)


# --- figure export -----------------------------------------------------------------------------------
def test_export_figure_from_scope_and_viewer_window():
    from nims.core.registry import PROCESSORS
    with tempfile.TemporaryDirectory() as tmp:
        w, d = _window(tmp)
        try:
            sw = w.open_scope(d, next(s for s in SCOPES if s.name.startswith("Traces")), "out")
            assert pump(lambda: sw.updates >= 1)
            assert pump(lambda: bool(find_plots(sw)), 2)  # new widgets are shown on the next event loop pass
            plots = find_plots(sw)
            assert plots and sw.export_button.isVisible()
            png = save_figure(sw, os.path.join(tmp, "scope.png"), 0, scale=2)
            svg = save_figure(sw, os.path.join(tmp, "scope.svg"), 0)
            assert _png_ok(png) and _svg_ok(svg)
            from PySide6.QtGui import QImage
            img1 = QImage(save_figure(sw, os.path.join(tmp, "s1.png"), 0, scale=1))
            assert QImage(png).width() >= 2 * img1.width() - 2
            # pyqtgraph's right-click "Export..." is routed to the same dialog
            view = plots[0][1].scene().views()[0]
            assert view.scene().contextMenu[0].text() == "Export figure…"
            # a viewer block window (Spectral viewer) exports the same way
            name = next((n for n in ("Spectral Viewer", "Signal Viewer") if n in PROCESSORS), None)
            if name is not None:
                v = w.add_processor(name, QPointF(300, 0), d)
                vw = w.open_viewer(v)
                assert vw is not None and pump(lambda: vw.last_result is not None, 10)
                pump(timeout=0.3)
                vplots = find_plots(vw)
                assert vplots   # graphs only: a window part is never exported
                assert _png_ok(save_figure(vw, os.path.join(tmp, "viewer.png"), 0, scale=1))
                assert _svg_ok(save_figure(vw, os.path.join(tmp, "viewer.svg"), 0))
                # the Pro editor redraws every graph of the window from its data
                from nims.gui.figures.extract import extract
                from nims.gui.figures.render import preview_png
                from nims.gui.figures.style import FigureStyle
                for label, item in vplots + plots:
                    spec = extract(item)
                    assert preview_png(spec, FigureStyle(), 400, 300)[1:4] == b"PNG", label
        finally:
            _close(w)
