"""Parameter editors on the canvas and in the dialog: only the settings that apply are shown (offscreen)."""
import dataclasses
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import numpy as np
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QApplication

from nims.framework.core import load_plugins
from nims.framework.datatype import EventData, SignalData
from nims.framework.graph import model as M

APP = QApplication.instance() or QApplication([])
load_plugins()

from nims.framework.gui.dialogs import ParamDialog  # noqa: E402
from nims.framework.gui.main_window import MainWindow  # noqa: E402

FS = 1000.0


def pump(cond=lambda: False, timeout=5.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        APP.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    APP.processEvents()
    return bool(cond())


def recording(n=5000):
    """4 channels; channel 4 ("TTL") has two 5 V pulses at 1 s and 3 s; 3 stored events."""
    rng = np.random.default_rng(0)
    data = rng.normal(size=(4, n)).astype(np.float32)
    data[3] = 0
    data[3, 1000:1050] = 5
    data[3, 3000:3050] = 5
    return SignalData(data=data, fs=FS, channels=[1, 2, 3, 4], channel_names=["", "", "", "TTL"],
                      events=EventData(np.array([0.5, 1.5, 2.5]), labels=["DIN1", "stim ch5", "DIN1"]))


def _window():
    w = MainWindow()
    w.resize(1200, 800)
    w.show()
    return w


def _data(w, obj, pos=QPointF(0, 0)):
    node = w.graph.add_node(M.DataNode())
    node.data = obj
    node.pos = (pos.x(), pos.y())
    return node


def _close(w, *windows):
    for x in windows:
        x.close()
    w.dirty = False
    w.live.wait(5000)
    w.close()
    pump(timeout=0.05)


def _visible(panel) -> list[str]:
    return [n for n, e in panel.editors.items() if e.isVisibleTo(panel)]


# --- inline block editors -------------------------------------------------------------------------------
def test_param_panel_shows_only_settings_of_the_source():
    w = _window()
    try:
        d = _data(w, recording())
        ev = w.add_processor("Events", QPointF(250, 0))
        w.graph.connect(d, "out", ev, "in")
        item = w.scene.node_items[ev.id]
        panel = item.param_panel
        assert _visible(panel) == ["source", "times", "label", "relative"] and not panel.more.isVisibleTo(panel)
        assert panel.editors["times"].full_text().startswith("add times")
        h_manual = item.boundingRect().height()
        panel.editors["source"].setCurrentText("Periodic")  # combo: committed at once, rows follow
        assert ev.params.source == "Periodic"
        pump(timeout=0.1)
        assert _visible(panel) == ["source", "interval", "start", "end"]
        assert panel.more.isVisibleTo(panel) and panel.more.text() == "▾ 2 more" and panel.hidden_count == 2
        panel.more.click()
        assert _visible(panel) == ["source", "interval", "start", "end", "label", "relative"]
        assert panel.more.text() == "▴ fewer"
        panel.more.click()
        panel.editors["source"].setCurrentText("From recording")
        pump(timeout=0.1)
        assert _visible(panel) == ["source", "only"] and not panel.more.isVisibleTo(panel)
        assert panel.hidden_count == 0 and item.boundingRect().height() < h_manual  # the block shrank
        assert panel.editors["only"].full_text().startswith("all")
        # changed elsewhere (window, undo): the rows follow too
        ev.set_params(dataclasses.replace(ev.params, source="Threshold", channel="4"))
        pump(timeout=0.1)
        assert _visible(panel) == ["source", "channel", "threshold", "edge"]
        assert panel.editors["channel"].full_text().startswith("4")
        # the threshold: "auto" or a number (anything else is refused)
        thr = panel.editors["threshold"]
        thr.setEditText("2.5")
        thr.lineEdit().editingFinished.emit()
        assert ev.params.threshold == "2.5"
        thr.setEditText("abc")
        thr.lineEdit().editingFinished.emit()
        assert ev.params.threshold == "2.5" and thr.currentText() == "2.5"
        # a ▾ value opens the editor window
        panel.editors["channel"].click()
        assert ev.id in w._viewer_windows
        win = w._viewer_windows[ev.id]
        _close(w, win)
    except Exception:
        _close(w)
        raise


def test_param_panel_rows_follow_connections():
    w = _window()
    try:
        d = _data(w, recording())
        ep = w.add_processor("Epochs", QPointF(250, 0))
        w.graph.connect(d, "out", ep, "in")
        panel = w.scene.node_items[ep.id].param_panel
        assert _visible(panel) == ["reject_bad", "length", "step"]  # fixed windows without events
        ev = w.add_processor("Events", QPointF(250, 200))
        w.graph.connect(ev, "out", ep, "events")
        pump(timeout=0.1)
        assert _visible(panel) == ["before", "after", "labels", "baseline"] and panel.hidden_count == 1
        w.graph.disconnect(w.graph.input_link(ep, "events"))
        pump(timeout=0.1)
        assert _visible(panel) == ["reject_bad", "length", "step"]
    finally:
        _close(w)


def test_param_dialog_conditional_rows():
    w = _window()
    try:
        ev = w.add_processor("Events", QPointF(250, 0))
        ev.set_params(dataclasses.replace(ev.params, interval=2.5, times="1, 2:stim"))
        dlg = ParamDialog(ev, w)
        assert dlg.row_visible("times") and not dlg.row_visible("interval")
        dlg.editors["source"].setCurrentText("Periodic")  # not yet applied to the block
        assert dlg.row_visible("interval") and dlg.row_visible("end") and not dlg.row_visible("times")
        assert ev.params.source == "Manual"
        dlg.editors["interval"].setValue(4.0)
        new = dlg.result_params()
        assert new.source == "Periodic" and new.interval == 4.0 and new.times == "1, 2:stim"  # hidden rows kept
        # picked lists are read-only here (chosen in the editor window), files get Browse…
        assert not dlg.editors["only"].isEnabled() and dlg.editors["path"].isEnabled()
        dlg.editors["source"].setCurrentText("File")
        assert dlg.row_visible("path") and not dlg.row_visible("interval")
        dlg.default_button.load_nims()
        assert dlg.row_visible("times")
        dlg.close()
        # a block with a show condition on another parameter
        ln = w.add_processor("Line noise removal", QPointF(250, 200))
        dlg = ParamDialog(ln, w)
        assert dlg.row_visible("window_s") and not dlg.row_visible("q")
        dlg.editors["method"].setCurrentIndex(1)
        assert dlg.row_visible("q") and not dlg.row_visible("window_s") and not dlg.row_visible("drift")
        dlg.close()
    finally:
        _close(w)


def test_a_double_click_on_the_settings_on_a_block_opens_the_block():
    # the settings drawn on the block cover much of it: a double-click on their background or a label opens the
    # block's window like a double-click on the block; inside an editor it stays with the editor
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QLabel
    w = _window()
    try:
        node = w.add_processor("Spike Detection", QPointF(0, 0))
        pump(timeout=0.2)
        item = w.scene.node_items[node.id]
        w.view.centerOn(item)
        pump(timeout=0.1)
        proxy = item._param_proxy
        label = next(l for l in proxy.widget().findChildren(QLabel) if l.isVisible() and l.text())
        at = w.view.mapFromScene(proxy.mapToScene(QPointF(label.geometry().center())))
        QTest.mouseDClick(w.view.viewport(), Qt.LeftButton, Qt.NoModifier, at)
        assert pump(lambda: node.id in getattr(w, "_viewer_windows", {}), timeout=5)
        w._viewer_windows[node.id].close()
        pump(timeout=0.1)
        from PySide6.QtWidgets import QAbstractSpinBox, QLineEdit
        editor = next(e for e in proxy.widget().editors.values()
                      if e.isVisible() and isinstance(e, (QLineEdit, QAbstractSpinBox)))
        at = w.view.mapFromScene(proxy.mapToScene(QPointF(editor.geometry().center())))
        QTest.mouseDClick(w.view.viewport(), Qt.LeftButton, Qt.NoModifier, at)
        pump(timeout=0.3)
        assert node.id not in getattr(w, "_viewer_windows", {})
    finally:
        _close(w)
