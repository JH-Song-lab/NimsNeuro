from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QMouseEvent, QPainter
from PySide6.QtWidgets import QGraphicsView

from .items import NodeItem, NoteItem


class GraphView(QGraphicsView):
    """Zoom with the wheel, pan with the middle button (or Space + drag), rubber-band select."""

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

    def wheelEvent(self, e):
        factor = 1.15 if e.angleDelta().y() > 0 else 1 / 1.15
        z = self.transform().m11() * factor
        if 0.15 < z < 4:
            self.scale(factor, factor)

    def _start_pan(self, e):
        self._pan_start = e.position()
        self.setCursor(Qt.ClosedHandCursor)

    def mousePressEvent(self, e: QMouseEvent):
        if e.button() == Qt.MiddleButton or (e.button() == Qt.LeftButton and self._space):
            self._start_pan(e)
            e.accept()
            return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e: QMouseEvent):
        if self._pan_start is not None:
            d = e.position() - self._pan_start
            self._pan_start = e.position()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - int(d.x()))
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - int(d.y()))
            e.accept()
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e: QMouseEvent):
        if self._pan_start is not None:
            self._pan_start = None
            self.setCursor(Qt.ArrowCursor)
            e.accept()
            return
        super().mouseReleaseEvent(e)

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

    def center_scene_pos(self) -> QPointF:
        return self.mapToScene(self.viewport().rect().center())
