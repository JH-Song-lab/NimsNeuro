from __future__ import annotations

from PySide6.QtCore import QPointF, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QMouseEvent, QPainter, QPainterPath
from PySide6.QtWidgets import QApplication, QGraphicsView, QRubberBand

from .items import NodeItem, NoteItem
from .leave_group import LeaveGroupButton
from .minimap import Minimap


class GraphView(QGraphicsView):
    """Zoom with the wheel. Pan: drag empty space with the left button, or the middle button anywhere (or
    Space + drag). Select several blocks: Shift / Ctrl + drag a rectangle on empty space (Ctrl adds to the
    selection), or drag a rectangle with the right button: the blocks in it are selected and their menu opens
    (selectionMenuRequested). A click on empty space clears the selection."""

    selectionMenuRequested = Signal(object)   # global position: the right-drag rectangle chose blocks

    def __init__(self, scene, parent=None):
        super().__init__(scene, parent)
        self.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing)
        self.setDragMode(QGraphicsView.RubberBandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setViewportUpdateMode(QGraphicsView.FullViewportUpdate)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setAcceptDrops(True)
        self._pan_start: QPointF | None = None
        self._space = False
        self._left_pan = False   # the current pan started with the left button on empty space
        self._right_start = None  # where the right button went down (a drag from there draws a rectangle)
        self._right_band: QRubberBand | None = None
        self._skip_menu = False   # the right-drag opened its own menu: no context menu for the same release
        self.minimap = Minimap(self)
        self.leave_group = LeaveGroupButton(self)

    def set_minimap(self, on: bool):
        self.minimap.setVisible(bool(on))
        if on:
            self.minimap.update()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.minimap.place()
        self.leave_group.place()

    def wheelEvent(self, e):
        factor = 1.15 if e.angleDelta().y() > 0 else 1 / 1.15
        z = self.transform().m11() * factor
        if 0.15 < z < 4:
            self.scale(factor, factor)
            self.minimap.schedule()

    def _start_pan(self, e):
        self._pan_start = e.position()
        self.setCursor(Qt.ClosedHandCursor)

    def mousePressEvent(self, e: QMouseEvent):
        if e.button() == Qt.RightButton:
            self._right_start = e.position().toPoint()
            self._skip_menu = False
        if e.button() == Qt.MiddleButton or (e.button() == Qt.LeftButton and self._space):
            self._start_pan(e)
            e.accept()
            return
        if (e.button() == Qt.LeftButton and not e.modifiers() & (Qt.ShiftModifier | Qt.ControlModifier)
                and self.itemAt(e.position().toPoint()) is None):
            # empty space: the scene still sees the click (ends an edit, clears the selection), then pan
            self.setDragMode(QGraphicsView.NoDrag)
            super().mousePressEvent(e)
            self._start_pan(e)
            self._left_pan = True
            return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e: QMouseEvent):
        if self._right_start is not None and e.buttons() & Qt.RightButton:
            pos = e.position().toPoint()
            if self._right_band is None and                     (pos - self._right_start).manhattanLength() >= QApplication.startDragDistance():
                self._right_band = QRubberBand(QRubberBand.Rectangle, self.viewport())
                self._right_band.show()
            if self._right_band is not None:
                self._right_band.setGeometry(QRect(self._right_start, pos).normalized())
                e.accept()
                return
        if self._pan_start is not None:
            d = e.position() - self._pan_start
            self._pan_start = e.position()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - int(d.x()))
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - int(d.y()))
            e.accept()
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e: QMouseEvent):
        if e.button() == Qt.RightButton and self._right_start is not None:
            start, self._right_start = self._right_start, None
            band, self._right_band = self._right_band, None
            if band is not None:   # a rectangle was dragged: select what it touches, then its menu
                band.hide()
                band.deleteLater()
                rect = QRect(start, e.position().toPoint()).normalized()
                path = QPainterPath()
                path.addPolygon(self.mapToScene(rect))
                path.closeSubpath()
                self.scene().setSelectionArea(path, Qt.ReplaceSelection, Qt.IntersectsItemShape)
                self._skip_menu = True
                self.selectionMenuRequested.emit(e.globalPosition().toPoint())
                e.accept()
                return
        if self._pan_start is not None:
            self._pan_start = None
            self.setCursor(Qt.ArrowCursor)
            if self._left_pan:
                self._left_pan = False
                super().mouseReleaseEvent(e)
                self.setDragMode(QGraphicsView.RubberBandDrag)
            e.accept()
            return
        super().mouseReleaseEvent(e)

    def contextMenuEvent(self, e):
        if self._skip_menu:
            self._skip_menu = False
            e.accept()
            return
        super().contextMenuEvent(e)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Space and not e.isAutoRepeat():
            self._space = True
            self.setCursor(Qt.OpenHandCursor)
        super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if e.key() == Qt.Key_Space and not e.isAutoRepeat():
            self._space = False
            self.setCursor(Qt.ArrowCursor)
        super().keyReleaseEvent(e)

    def fit_all(self):
        items = [i for i in self.scene().items() if isinstance(i, (NodeItem, NoteItem))]
        if not items:
            self.resetTransform()
            self.centerOn(0, 0)
            return
        r = QRectF()
        for i in items:
            r = r.united(i.sceneBoundingRect())
        self.fitInView(r.adjusted(-80, -80, 80, 80), Qt.KeepAspectRatio)
        if self.transform().m11() > 1.2:
            self.resetTransform()
            self.scale(1.2, 1.2)
            self.centerOn(r.center())

    def fit_rect(self, r: QRectF):
        """Show the scene rectangle r (zoomed in at most to 1.5x)."""
        self.fitInView(r.adjusted(-60, -60, 60, 60), Qt.KeepAspectRatio)
        if self.transform().m11() > 1.5:
            self.resetTransform()
            self.scale(1.5, 1.5)
            self.centerOn(r.center())

    def center_scene_pos(self) -> QPointF:
        return self.mapToScene(self.viewport().rect().center())
