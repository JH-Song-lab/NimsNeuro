"""Minimap: the whole pipeline drawn small in a corner of the canvas (toolbar View ▸ Map).

Every block is a small rectangle in its canvas colour (data blue, processors yellow, analysis-with-window
light blue, editors violet, views dark, frames outlined), links are thin lines, and the blue box is the part
of the canvas the screen shows now. Click or drag in the map to move the view there; the wheel over the map
zooms the canvas. It redraws a moment after the canvas changes (so a drag stays smooth).
"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget

from .items import DataItem, ForEachItem, LinkItem, NodeItem, NoteItem, SinkItem
from .items.viewer_item import ViewerItem

SIZE = (220, 150)
MARGIN = 10
PAD = 40.0          # scene units around the content
BG = QColor(255, 255, 255, 225)
BORDER = QColor("#b0bec5")
VIEW_BOX = QColor("#1e88e5")
LINK = QColor("#90a4ae")
NOTE = QColor("#fff59d")


class Minimap(QWidget):
    def __init__(self, view):
        super().__init__(view)
        self.view = view
        self.resize(*SIZE)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("Map of the whole canvas: click or drag to move there (View ▸ Map hides it)")
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(60)
        self._timer.timeout.connect(self.update)
        self._frozen = None   # the mapping while the mouse drags in the map (the box moves, the map holds still)
        view.scene().changed.connect(lambda _rects: self.schedule())
        view.horizontalScrollBar().valueChanged.connect(lambda _v: self.schedule())
        view.verticalScrollBar().valueChanged.connect(lambda _v: self.schedule())
        self.place()

    def schedule(self):
        if self.isVisible() and not self._timer.isActive():
            self._timer.start()

    def place(self):
        """Bottom-right corner of the canvas."""
        vp = self.view.viewport().geometry()
        self.move(vp.right() - self.width() - MARGIN, vp.bottom() - self.height() - MARGIN)
        self.raise_()

    # geometry --------------------------------------------------------------------------------------
    def _items(self):
        return [i for i in self.view.scene().items() if isinstance(i, (NodeItem, NoteItem)) and i.isVisible()]

    def visible_rect(self) -> QRectF:
        return self.view.mapToScene(self.view.viewport().rect()).boundingRect()

    def content_rect(self) -> QRectF:
        r = QRectF()
        for i in self._items():
            r = r.united(i.sceneBoundingRect())
        return r.adjusted(-PAD, -PAD, PAD, PAD) if not r.isNull() else QRectF(-200, -150, 400, 300)

    def _mapping(self):
        """(scene rect shown, scale, offset) so the content and the visible box both fit the widget."""
        src = self.content_rect().united(self.visible_rect())
        w, h = self.width() - 8, self.height() - 8
        k = min(w / max(src.width(), 1.0), h / max(src.height(), 1.0))
        off = QPointF(4 + (w - src.width() * k) / 2, 4 + (h - src.height() * k) / 2)
        return src, k, off

    def to_map(self, p: QPointF, src: QRectF, k: float, off: QPointF) -> QPointF:
        return QPointF((p.x() - src.left()) * k, (p.y() - src.top()) * k) + off

    def to_scene(self, p: QPointF) -> QPointF:
        src, k, off = self._frozen or self._mapping()
        q = p - off
        return QPointF(src.left() + q.x() / k, src.top() + q.y() / k)

    # painting --------------------------------------------------------------------------------------
    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(BORDER, 1))
        p.setBrush(BG)
        p.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 6, 6)
        src, k, off = self._frozen or self._mapping()

        def rect_of(r: QRectF) -> QRectF:
            a, b = self.to_map(r.topLeft(), src, k, off), self.to_map(r.bottomRight(), src, k, off)
            return QRectF(a, b)
        scene = self.view.scene()
        p.setPen(QPen(LINK, 1))
        for li in scene.items():
            if isinstance(li, LinkItem) and li.isVisible():
                path = li.path()
                if not path.isEmpty():
                    p.drawLine(self.to_map(li.mapToScene(path.pointAtPercent(0)), src, k, off),
                               self.to_map(li.mapToScene(path.pointAtPercent(1)), src, k, off))
        for i in self._items():
            if isinstance(i, ForEachItem):
                p.setPen(QPen(QColor("#5e35b1"), 1, Qt.DashLine))
                p.setBrush(Qt.NoBrush)
                p.drawRect(rect_of(i.mapRectToScene(i.body)))
            elif isinstance(i, NoteItem):
                p.setPen(Qt.NoPen)
                p.setBrush(NOTE)
                p.drawRect(rect_of(i.sceneBoundingRect()))
            else:
                p.setPen(QPen(QColor("#546e7a"), 0.8))
                p.setBrush(self._colour(i))
                r = rect_of(i.mapRectToScene(i.body))
                if r.width() < 3:
                    r.setWidth(3)
                if r.height() < 3:
                    r.setHeight(3)
                p.drawRect(r)
        p.setPen(QPen(VIEW_BOX, 1.6))
        p.setBrush(QColor(30, 136, 229, 30))
        p.drawRect(rect_of(self.visible_rect()))
        p.end()

    @staticmethod
    def _colour(item) -> QColor:
        if isinstance(item, ViewerItem):
            return QColor("#37474f")
        if isinstance(item, DataItem):
            return QColor("#1e88e5")
        if isinstance(item, SinkItem):
            return QColor("#a5d6a7")
        fill = getattr(item, "fill_color", None)
        if callable(fill):
            try:
                c = QColor(fill())
                if c.isValid():
                    return c
            except Exception:
                pass
        return QColor("#cfd8dc")

    # navigation -------------------------------------------------------------------------------------
    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._frozen = self._mapping()
            self.view.centerOn(self.to_scene(e.position()))
            e.accept()

    def mouseReleaseEvent(self, e):
        self._frozen = None
        self.update()
        e.accept()

    def mouseMoveEvent(self, e):
        if e.buttons() & Qt.LeftButton:
            self.view.centerOn(self.to_scene(e.position()))
            e.accept()

    def wheelEvent(self, e):
        self.view.wheelEvent(e)

    def showEvent(self, e):
        self.place()
        super().showEvent(e)
