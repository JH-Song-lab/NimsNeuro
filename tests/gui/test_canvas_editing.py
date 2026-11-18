"""Canvas editing: copy / cut / paste / duplicate with parameters and links, align / distribute / tidy up,
arrow-key nudge, chain selection, left-drag panning and the block marks (offscreen Qt)."""
import dataclasses
import json
import os
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QKeyEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from helpers.qt import close_window as _close, pump, window_with_files as _window  # noqa: E402
from nims.framework.graph import model as M  # noqa: E402
from nims.framework.gui.main_window.clipboard_actions import MIME  # noqa: E402

FILTER = "Frequency filter"


def _chain(w, d):
    """data → filter (low cut 3 Hz) → filter → RAM, with the second filter's low cut changed."""
    f1 = w.add_processor(FILTER, QPointF(300, 0), d)
    f2 = w.add_processor(FILTER, QPointF(520, 80), f1)
    f2.set_params(dataclasses.replace(f2.params, low=3.0))
    return f1, f2


def _select(w, nodes):
    w.scene.clearSelection()
    for n in nodes:
        w.scene.node_items[n.id].setSelected(True)


def _processors(w):
    return [n for n in w.graph.nodes.values() if isinstance(n, M.ProcessorNode)]


def _body(w, n):
    item = w.scene.node_items[n.id]
    return item.mapRectToScene(item.body)


def test_copy_paste_keeps_parameters_and_inner_links():
    with tempfile.TemporaryDirectory() as tmp:
        w, (d,) = _window(tmp)
        try:
            f1, f2 = _chain(w, d)
            _select(w, [f1, f2])
            assert w.copy_selected()
            payload = json.loads(bytes(QApplication.clipboard().mimeData().data(MIME)).decode())
            assert len(payload["nodes"]) == 2 and len(payload["links"]) == 1   # the link from the data is left out
            w.paste(at=QPointF(900, 400))
            new = [n for n in _processors(w) if n.id not in (f1.id, f2.id)]
            assert len(new) == 2 and {n.id for n in w.scene.selected_nodes()} == {n.id for n in new}
            low = sorted(n.params.low for n in new)
            assert low == sorted([f1.params.low, 3.0])
            links = [l for l in w.graph.links.values() if l.dst in {n.id for n in new}]
            assert len(links) == 1 and {links[0].src, links[0].dst} == {n.id for n in new}
            top_left = min(_body(w, n).left() for n in new)
            assert abs(min(n.pos[0] for n in new) - 900) < 1 and top_left > 800
            # cut: copied, then gone; undo brings it back
            w.flush_history()                       # the paste is one undo step, the cut the next
            _select(w, new)
            w.cut_selected()
            assert len(_processors(w)) == 2
            w.flush_history()
            w.undo()
            assert len(_processors(w)) == 4
        finally:
            _close(w)


def test_duplicate_keeps_links_between_copies():
    with tempfile.TemporaryDirectory() as tmp:
        w, (d,) = _window(tmp)
        try:
            f1, f2 = _chain(w, d)
            _select(w, [f1, f2])
            w.duplicate_selected()
            new = [n for n in _processors(w) if n.id not in (f1.id, f2.id)]
            assert len(new) == 2
            assert any(l.src in {n.id for n in new} and l.dst in {n.id for n in new} for l in w.graph.links.values())
            assert sorted(n.pos for n in new) == sorted((x + 40, y + 40) for x, y in (f1.pos, f2.pos))
        finally:
            _close(w)


def test_align_distribute_and_tidy_up():
    with tempfile.TemporaryDirectory() as tmp:
        w, (d,) = _window(tmp)
        try:
            f1, f2 = _chain(w, d)
            f3 = w.add_processor(FILTER, QPointF(700, -120), f2)
            _select(w, [f1, f2, f3])
            w.align_row()
            ys = {round(_body(w, n).center().y(), 1) for n in (f1, f2, f3)}
            assert len(ys) == 1                                                   # links run straight
            w.distribute(horizontal=True)
            rects = sorted((w.scene.node_items[n.id].sceneBoundingRect() for n in (f1, f2, f3)), key=lambda r: r.left())
            gaps = [round(b.left() - a.right(), 1) for a, b in zip(rects, rects[1:])]
            assert gaps[0] == gaps[1] and gaps[0] >= 30
            w.align_column()
            xs = {round(_body(w, n).center().x(), 1) for n in (f1, f2, f3)}
            assert len(xs) == 1
            w.tidy_up()                                                           # back to pipeline order
            assert _body(w, f1).left() < _body(w, f2).left() < _body(w, f3).left()
            # nudge with the arrow keys
            x0 = f1.pos[0]
            _select(w, [f1])
            w.scene.keyPressEvent(QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Right, Qt.NoModifier))
            w.scene.keyPressEvent(QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Right, Qt.ShiftModifier))
            assert abs(f1.pos[0] - (x0 + 25)) < 0.01
        finally:
            _close(w)


def test_select_chain_and_fit():
    with tempfile.TemporaryDirectory() as tmp:
        w, (d,) = _window(tmp)
        try:
            f1, f2 = _chain(w, d)
            _select(w, [f2])
            w.select_chain(up=True, down=False)
            assert {n.id for n in w.scene.selected_nodes()} == {d.id, f1.id, f2.id}
            _select(w, [d])
            w.select_chain(up=False, down=True)
            assert {n.id for n in w.scene.selected_nodes()} == {d.id, f1.id, f2.id}
            w.fit_selection()
        finally:
            _close(w)


def test_left_drag_on_empty_space_pans_and_clears_selection():
    with tempfile.TemporaryDirectory() as tmp:
        w, (d,) = _window(tmp)
        try:
            f1, _ = _chain(w, d)
            v = w.view
            pump(timeout=0.1)
            empty = None
            for x in range(20, v.viewport().width() - 20, 40):
                for y in range(20, v.viewport().height() - 20, 40):
                    if v.itemAt(QPoint(x, y)) is None:
                        empty = QPoint(x, y)
                        break
                if empty is not None:
                    break
            assert empty is not None
            _select(w, [f1])
            before = v.mapToScene(empty)
            QTest.mousePress(v.viewport(), Qt.LeftButton, Qt.NoModifier, empty)
            for k in range(1, 4):
                QTest.mouseMove(v.viewport(), empty + QPoint(20 * k, 10 * k))
            QTest.mouseRelease(v.viewport(), Qt.LeftButton, Qt.NoModifier, empty + QPoint(60, 30))
            assert not w.scene.selected_nodes()                                    # the click cleared it
            moved = before - v.mapToScene(empty)
            assert abs(moved.x() - 60) < 1 and abs(moved.y() - 30) < 1            # the view followed the mouse
            assert v.dragMode() == v.DragMode.RubberBandDrag                       # Shift / Ctrl + drag selects
        finally:
            _close(w)


def test_block_marks_and_fill():
    with tempfile.TemporaryDirectory() as tmp:
        w, (d,) = _window(tmp)
        try:
            from nims.framework.gui.canvas.items.block_marks import EDITOR, PLOT
            items = {name: w.scene.node_items[w.add_processor(name, QPointF(300, 150 * i), d).id]
                     for i, name in enumerate(("Spectral analysis", "Channel editor", FILTER, "Spike-triggered average"))}
            assert items["Spectral analysis"].mark == PLOT and items["Channel editor"].mark == EDITOR
            assert items[FILTER].mark == ""
            for item in items.values():
                r = getattr(item, "_mark_rect")
                if item.mark:
                    assert item.shape_path().contains(r.center()) and item.body.contains(r)
            fills = {name: item.fill_color().name() for name, item in items.items()}
            assert len({fills["Spectral analysis"], fills["Channel editor"], fills[FILTER]}) == 3
        finally:
            _close(w)


def _drag(view, a: QPoint, b: QPoint, mods=Qt.NoModifier):
    QTest.mousePress(view.viewport(), Qt.LeftButton, mods, a)
    for k in range(1, 6):
        QTest.mouseMove(view.viewport(), a + (b - a) * (k / 5))
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, mods, b)


def test_grid_snap_while_dragging_keeps_the_arrangement():
    from nims.framework.gui.canvas.snap import GRID
    with tempfile.TemporaryDirectory() as tmp:
        w, (d,) = _window(tmp)
        try:
            f1, f2 = _chain(w, d)
            w.a_snap.setChecked(True)
            v = w.view
            v.resetTransform()
            v.centerOn(_body(w, f1).center())
            pump(timeout=0.1)
            f2_item = w.scene.node_items[f2.id]
            f2_item.setPos(f2_item.pos() + QPointF(7.3, 3.1))           # off the grid
            _select(w, [f1, f2])
            rel = QPointF(*f2.pos) - QPointF(*f1.pos)
            start = v.mapFromScene(_body(w, f1).center() + QPointF(-15, 0))   # inside the triangle
            _drag(v, start, start + QPoint(47, 33))
            c = _body(w, f1).center()
            assert c.x() % GRID == 0 and c.y() % GRID == 0                      # the grabbed block lands on the grid
            assert QPointF(*f2.pos) - QPointF(*f1.pos) == rel                   # the other one keeps its offset
            # Alt: free placement
            x0 = f1.pos[0]
            start = v.mapFromScene(_body(w, f1).center() + QPointF(-15, 0))
            _drag(v, start, start + QPoint(7, 0), Qt.AltModifier)
            assert abs(f1.pos[0] - x0 - 7) < 1.01
            # off: no snapping
            w.a_snap.setChecked(False)
            x0 = f1.pos[0]
            start = v.mapFromScene(_body(w, f1).center() + QPointF(-15, 0))
            _drag(v, start, start + QPoint(13, 0))
            assert abs(f1.pos[0] - x0 - 13) < 1.01
            w.a_snap.setChecked(True)
        finally:
            _close(w)


def test_minimap_shows_everything_and_moves_the_view():
    with tempfile.TemporaryDirectory() as tmp:
        w, (d,) = _window(tmp)
        try:
            f1, _ = _chain(w, d)
            far = w.add_processor(FILTER, QPointF(4000, 2500), f1)
            w.a_map.setChecked(True)
            m = w.view.minimap
            pump(timeout=0.1)
            assert m.isVisible() and w.view.viewport().geometry().contains(m.geometry())
            assert m.content_rect().contains(_body(w, far))
            src, k, off = m._mapping()
            target = m.to_map(_body(w, far).center(), src, k, off)
            QTest.mouseClick(m, Qt.LeftButton, Qt.NoModifier, target.toPoint())
            assert m.visible_rect().contains(_body(w, far).center())             # the view went there
            m.grab()                                                               # paints without errors
            w.a_map.setChecked(False)
            assert not m.isVisible()
            w.a_map.setChecked(True)
        finally:
            _close(w)
