"""Chosen blocks: Run (processors too) / Stop / Clear from memory, the right-drag rectangle that chooses blocks and
opens their menu, and Live cancelling a computation nobody needs any more (offscreen Qt)."""
import time
from dataclasses import dataclass, replace

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QMenu

from helpers.qt import APP, add_sample, close_window, main_window, pump  # noqa: F401
from nims.framework.core.params import param
from nims.framework.core.registry import processor
from nims.framework.core.run_control import progress
from nims.framework.datatype import SignalData
from nims.framework.graph import memory
from nims.framework.graph import model as M
from nims.framework.gui.live_controller import STOPPED

FINISHED = []


@dataclass
class SlowParams:
    n: int = param(100)
    k: float = param(1.0)


@processor("_SlowSteps", inputs={"in": SignalData}, outputs={"out": SignalData}, params=SlowParams, category="_test")
def _slow(p, **inputs):
    for i in range(p.n):
        progress(i, p.n)
        time.sleep(0.01)
    FINISHED.append(p.k)
    x = inputs["in"]
    return x.derive(x.data * p.k)


def test_run_chosen_processors_then_clear_them_from_memory():
    w = main_window()
    try:
        src = add_sample(w, "signal")
        a = w.add_processor("_SlowSteps", QPointF(250, 0), src)
        a.set_params(replace(a.params, n=2))
        assert not w.can_stop([a])                                # nothing computes it
        w.run_nodes([a])
        assert pump(lambda: not w.busy) and a.state == M.DONE   # a processor alone can be run now
        size = memory.held_bytes(w.ws.graph, [a], w.live.cache)
        assert size > 0
        menu = QMenu()
        w._multi_menu(menu, [src, a])
        entries = {act.text(): act.isEnabled() for act in menu.actions() if act.text()}
        assert entries["Run selected"] and not entries["Stop"]
        assert entries[f"Clear from memory ({memory.format_bytes(memory.held_bytes(w.ws.graph, [src, a], w.live.cache))})"]
        w.clear_nodes_memory([a])
        assert memory.held_bytes(w.ws.graph, [a], w.live.cache) == 0
        assert f"freed {memory.format_bytes(size)} from 1 block(s)" in w.log_view.toPlainText()
    finally:
        close_window(w)


def test_stop_a_window_computation_and_live_cancels_outdated_ones():
    w = main_window()
    try:
        src = add_sample(w, "signal")
        a = w.add_processor("_SlowSteps", QPointF(250, 0), src)
        errors, results, steps = [], [], []
        w.live.subProgress.connect(lambda sid, title, f: steps.append((title, f)))
        sub = w.live.subscribe(a, on_result=results.append, on_error=errors.append)
        assert pump(lambda: steps)                                 # the window hears the block's progress
        assert steps[0][0] == a.title and w.can_stop([a])
        w.stop_nodes([a])
        assert pump(lambda: errors) and errors == [STOPPED] and not results

        FINISHED.clear()
        w.live.request([sub], now=True)
        assert pump(lambda: len(steps) > 3)
        a.set_params(replace(a.params, k=3.0))                     # the value being computed is not wanted now
        assert pump(lambda: results, timeout=15)
        assert FINISHED == [3.0]                                   # the older computation was cancelled
    finally:
        close_window(w)


def _mouse(kind, pos: QPoint, button, buttons):
    return QMouseEvent(kind, QPointF(pos), QPointF(pos), button, buttons, Qt.NoModifier)


def test_right_drag_chooses_blocks_and_asks_for_their_menu():
    w = main_window()
    try:
        src = add_sample(w, "signal")
        a = w.add_processor("_SlowSteps", QPointF(300, 0), src)
        far = w.add_processor("_SlowSteps", QPointF(1200, 600), a)
        w.view.fit_all()
        APP.processEvents()
        w.view.selectionMenuRequested.disconnect(w.on_selection_menu)   # no modal menu in a test
        asked = []
        w.view.selectionMenuRequested.connect(asked.append)
        rect = w.view.mapFromScene(w.scene.node_items[src.id].sceneBoundingRect().united(
            w.scene.node_items[a.id].sceneBoundingRect())).boundingRect()
        start, end = rect.topLeft() - QPoint(8, 8), rect.bottomRight() + QPoint(8, 8)
        v = w.view
        v.mousePressEvent(_mouse(QEvent.MouseButtonPress, start, Qt.RightButton, Qt.RightButton))
        v.mouseMoveEvent(_mouse(QEvent.MouseMove, (start + end) / 2, Qt.NoButton, Qt.RightButton))
        v.mouseMoveEvent(_mouse(QEvent.MouseMove, end, Qt.NoButton, Qt.RightButton))
        v.mouseReleaseEvent(_mouse(QEvent.MouseButtonRelease, end, Qt.RightButton, Qt.NoButton))
        chosen = {n.id for n in w.scene.selected_nodes()}
        assert chosen == {src.id, a.id} and far.id not in chosen and len(asked) == 1
    finally:
        close_window(w)


def test_memory_status_and_panel_show_computing_and_held_blocks():
    w = main_window()
    try:
        src = add_sample(w, "signal")
        a = w.add_processor("_SlowSteps", QPointF(250, 0), src)
        a.set_params(replace(a.params, n=2))
        w.run_nodes([a])
        assert pump(lambda: not w.busy)
        status = w.live_status
        status.update_state()
        held = memory.summary(w.ws.graph, w.live.cache)["held"]
        assert held > 0 and f"held {memory.format_bytes(held)}" in status.memory.text()
        panel = status.panel
        panel.popup_at(status.memory)
        assert a.title in [n.title for n, _k, _s in memory.overview(w.ws.graph, w.live.cache)["blocks"]]
        assert panel.computing_rows() == []
        errors = []
        a.set_params(replace(a.params, n=300))
        sub = w.live.subscribe(a, on_result=lambda r: None, on_error=errors.append)
        assert pump(lambda: a.run_progress is not None)
        rows = panel.computing_rows()
        assert len(rows) == 1 and rows[0][0].startswith(f"Window on {a.title}: computing {a.title}")
        rows[0][1]()                                                 # its Stop
        assert pump(lambda: errors) and errors == [STOPPED]
        w.live.unsubscribe(sub)
        panel.hide()
    finally:
        close_window(w)
