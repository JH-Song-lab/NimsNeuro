"""Spike Curation part: a plot where a drag selects instead of panning.

SelectPlot is a PlotWidget whose view box turns a left drag into a selection gesture when the selection
mode is on (`select_mode = True`, e.g. a toggle button) or Ctrl is held:
    "line"  a straight cut line (waveforms that cross it are selected)
    "box"   a rectangle (points inside are selected)
A plain click emits `clicked(x, y, additive)`; a finished gesture emits `selected(kind, p0, p1, additive)`
in data coordinates. Shift = add to the selection. Without the mode, dragging pans / zooms as usual.
"""
from __future__ import annotations

import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPen
from PySide6.QtWidgets import QGraphicsLineItem, QGraphicsRectItem

GESTURE_PEN = QPen(QColor(198, 40, 40), 0)


class _SelectViewBox(pg.ViewBox):
    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self._shape = None
        self._start = None

    def _active(self, ev) -> bool:
        return self.owner.select_mode or bool(ev.modifiers() & Qt.ControlModifier)

    def mouseDragEvent(self, ev, axis=None):
        if ev.button() != Qt.LeftButton or (self._start is None and not self._active(ev)):
            super().mouseDragEvent(ev, axis)
            return
        ev.accept()
        p = self.mapSceneToView(ev.scenePos())
        if ev.isStart():
            self._start = self.mapSceneToView(ev.buttonDownScenePos())
            shape = QGraphicsLineItem() if self.owner.gesture == "line" else QGraphicsRectItem()
            shape.setPen(GESTURE_PEN)
            shape.setZValue(1000)
            self.addItem(shape, ignoreBounds=True)
            self._shape = shape
        if self._shape is None or self._start is None:
            return
        a = self._start
        if isinstance(self._shape, QGraphicsLineItem):
            self._shape.setLine(a.x(), a.y(), p.x(), p.y())
        else:
            self._shape.setRect(QRectF(QPointF(min(a.x(), p.x()), min(a.y(), p.y())),
                                       QPointF(max(a.x(), p.x()), max(a.y(), p.y()))))
        if ev.isFinish():
            self.removeItem(self._shape)
            self._shape = None
            start, self._start = self._start, None
            additive = bool(ev.modifiers() & Qt.ShiftModifier)
            self.owner.selected.emit(self.owner.gesture, (start.x(), start.y()), (p.x(), p.y()), additive)

    def mouseClickEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            ev.accept()
            p = self.mapSceneToView(ev.scenePos())
            self.owner.clicked.emit(p.x(), p.y(), bool(ev.modifiers() & Qt.ShiftModifier))
        else:
            super().mouseClickEvent(ev)


class SelectPlot(pg.PlotWidget):
    selected = Signal(str, tuple, tuple, bool)   # kind, (x0, y0), (x1, y1), additive
    clicked = Signal(float, float, bool)         # x, y, additive

    select_mode = False      # class defaults: the view box may ask before __init__ has run
    gesture = "line"

    def __init__(self, gesture: str = "line", parent=None):
        super().__init__(parent=parent, viewBox=_SelectViewBox(self))
        self.gesture = gesture
        self.plotItem.setDownsampling(ds=1, auto=False)
        self.plotItem.setClipToView(False)
