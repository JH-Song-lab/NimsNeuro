"""Spike Curation part: a plot where a drag selects instead of panning.

SelectPlot is a PlotWidget whose view box turns a left drag into a selection gesture when the selection
mode is on (`select_mode = True`, e.g. a toggle button) or Ctrl is held:
    "line"  a straight cut line (waveforms that cross it are selected)
    "polygon"  clicks set the corners of a polygon (a line follows the mouse); a double click, or a click on
            the first corner, closes it → `polygon([(x, y), ...], additive)`; a right click (or
            cancel_polygon(), e.g. Esc) drops it. A drag pans as usual.
A plain click emits `clicked(x, y, additive)`; a finished gesture emits `selected(kind, p0, p1, additive)`
in data coordinates. Shift = add to the selection. Without the mode, dragging pans / zooms as usual.
"""
from __future__ import annotations

import pyqtgraph as pg
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QPainterPath, QPen
from PySide6.QtWidgets import QGraphicsLineItem, QGraphicsPathItem

GESTURE_PEN = QPen(QColor(198, 40, 40), 0)
CLOSE_PX = 8          # a click this close to the first corner closes the polygon


class _SelectViewBox(pg.ViewBox):
    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self._shape = None
        self._start = None
        self._corners: list[QPointF] = []
        self._outline = None
        self.setAcceptHoverEvents(True)

    def _active(self, ev) -> bool:
        """A drag draws the cut line (line gesture only; a polygon is clicked)."""
        return self.owner.gesture == "line" and (self.owner.select_mode or bool(ev.modifiers() & Qt.ControlModifier))

    def mouseDragEvent(self, ev, axis=None):
        if ev.button() != Qt.LeftButton or (self._start is None and not self._active(ev)):
            super().mouseDragEvent(ev, axis)
            return
        ev.accept()
        p = self.mapSceneToView(ev.scenePos())
        if ev.isStart():
            self._start = self.mapSceneToView(ev.buttonDownScenePos())
            shape = QGraphicsLineItem()
            shape.setPen(GESTURE_PEN)
            shape.setZValue(1000)
            self.addItem(shape, ignoreBounds=True)
            self._shape = shape
        if self._shape is None or self._start is None:
            return
        a = self._start
        self._shape.setLine(a.x(), a.y(), p.x(), p.y())
        if ev.isFinish():
            self.removeItem(self._shape)
            self._shape = None
            start, self._start = self._start, None
            additive = bool(ev.modifiers() & Qt.ShiftModifier)
            self.owner.selected.emit("line", (start.x(), start.y()), (p.x(), p.y()), additive)

    # polygon ------------------------------------------------------------------------------------------
    def _polygon_mode(self) -> bool:
        return self.owner.gesture == "polygon" and self.owner.select_mode

    def _draw_outline(self, to: QPointF | None = None):
        if self._outline is None:
            self._outline = QGraphicsPathItem()
            self._outline.setPen(GESTURE_PEN)
            self._outline.setZValue(1000)
            self.addItem(self._outline, ignoreBounds=True)
        path = QPainterPath(self._corners[0])
        for q in self._corners[1:] + ([to] if to is not None else []):
            path.lineTo(q)
        self._outline.setPath(path)

    def cancel_polygon(self):
        self._corners = []
        if self._outline is not None:
            self.removeItem(self._outline)
            self._outline = None

    def _close_polygon(self, additive: bool):
        corners = [(q.x(), q.y()) for q in self._corners]
        self.cancel_polygon()
        if len(corners) >= 3:
            self.owner.polygon.emit(corners, additive)

    def hoverEvent(self, ev):
        if self._corners and not ev.isExit():
            self._draw_outline(self.mapSceneToView(ev.scenePos()))

    def mouseClickEvent(self, ev):
        if self._polygon_mode() and ev.button() == Qt.LeftButton:
            ev.accept()
            additive = bool(ev.modifiers() & Qt.ShiftModifier)
            if ev.double():
                self._close_polygon(additive)
                return
            if len(self._corners) >= 3:
                first = self.mapViewToScene(self._corners[0])
                d = first - ev.scenePos()
                if (d.x() ** 2 + d.y() ** 2) ** 0.5 <= CLOSE_PX:
                    self._close_polygon(additive)
                    return
            self._corners.append(self.mapSceneToView(ev.scenePos()))
            self._draw_outline()
            return
        if self._corners and ev.button() == Qt.RightButton:
            ev.accept()
            self.cancel_polygon()
            return
        if ev.button() == Qt.LeftButton:
            ev.accept()
            p = self.mapSceneToView(ev.scenePos())
            self.owner.clicked.emit(p.x(), p.y(), bool(ev.modifiers() & Qt.ShiftModifier))
        else:
            super().mouseClickEvent(ev)


class SelectPlot(pg.PlotWidget):
    selected = Signal(str, tuple, tuple, bool)   # kind, (x0, y0), (x1, y1), additive
    clicked = Signal(float, float, bool)         # x, y, additive
    polygon = Signal(list, bool)                 # [(x, y), ...] corners, additive

    select_mode = False      # class defaults: the view box may ask before __init__ has run
    gesture = "line"

    def __init__(self, gesture: str = "line", parent=None):
        super().__init__(parent=parent, viewBox=_SelectViewBox(self))
        self.gesture = gesture
        self.plotItem.setDownsampling(ds=1, auto=False)
        self.plotItem.setClipToView(False)

    def cancel_polygon(self):
        self.plotItem.getViewBox().cancel_polygon()

    def add_corner(self, x: float, y: float):
        """A polygon corner at data (x, y), as a click would (tests / scripts)."""
        vb = self.plotItem.getViewBox()
        vb._corners.append(QPointF(x, y))
        vb._draw_outline()

    def close_polygon(self, additive: bool = False):
        self.plotItem.getViewBox()._close_polygon(additive)
