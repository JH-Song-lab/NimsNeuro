"""The mark drawn inside a computing block's triangle, telling what kind of block it is at a glance.

    mark_size(kind) -> (w, h)          room the mark needs inside the shape
    draw_mark(painter, rect, kind)     draw it in `rect`

kind "plot": the block's window draws its data (Spectral analysis, Spike Detection, PSTH, …): axes with a
peaked curve, on a light blue block. kind "editor": a Data Editor block (changes the channels, the time or the
sampling rate): scissors, on a violet block. Display-only view blocks are monitors instead (viewer_item.py).
"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainterPath, QPen, QPolygonF

PLOT, EDITOR = "plot", "editor"
AXES = QColor("#546e7a")
CURVE = QColor("#1e88e5")
SCISSORS = QColor("#7b1fa2")
SIZES = {PLOT: (28.0, 20.0), EDITOR: (26.0, 22.0)}
_SHOWS_PLOT: dict[str, bool] = {}   # block name -> its window draws the data (looked up once)


def block_shows_plot(spec) -> bool:
    if spec is None:
        return False
    if spec.name not in _SHOWS_PLOT:
        try:
            from nims.framework.gui.viewers import shows_plot
            _SHOWS_PLOT[spec.name] = shows_plot(spec)
        except Exception:
            _SHOWS_PLOT[spec.name] = False
    return _SHOWS_PLOT[spec.name]


def mark_size(kind: str) -> tuple[float, float]:
    return SIZES.get(kind, (0.0, 0.0))


def draw_mark(p, r: QRectF, kind: str):
    if kind == PLOT:
        _plot(p, r)
    elif kind == EDITOR:
        _scissors(p, r)


def _plot(p, r: QRectF):
    x0, x1, y0, y1 = r.left() + 1, r.right(), r.bottom() - 1, r.top() + 1
    p.setBrush(Qt.NoBrush)
    p.setPen(QPen(AXES, 1.4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.drawPolyline(QPolygonF([QPointF(x0, y1), QPointF(x0, y0), QPointF(x1, y0)]))
    w, h = x1 - x0, y0 - y1
    curve = QPainterPath(QPointF(x0 + 2, y0 - h * 0.15))
    curve.cubicTo(QPointF(x0 + w * 0.28, y0 - h * 0.15), QPointF(x0 + w * 0.3, y1 + 1), QPointF(x0 + w * 0.42, y1 + 1))
    curve.cubicTo(QPointF(x0 + w * 0.55, y1 + 1), QPointF(x0 + w * 0.56, y0 - h * 0.45),
                  QPointF(x0 + w * 0.7, y0 - h * 0.45))
    curve.lineTo(x1 - 1, y0 - h * 0.3)
    p.setPen(QPen(CURVE, 2.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.drawPath(curve)


def _scissors(p, r: QRectF):
    """Open scissors pointing right: two finger rings on the left, blades crossing at the pivot."""
    cy = r.center().y()
    ring = r.height() * 0.2
    top, bottom = QPointF(r.left() + ring + 1, cy - r.height() * 0.27), QPointF(r.left() + ring + 1,
                                                                                  cy + r.height() * 0.27)
    pivot = QPointF(r.left() + r.width() * 0.5, cy)
    tip_up, tip_down = QPointF(r.right(), cy - r.height() * 0.42), QPointF(r.right(), cy + r.height() * 0.42)
    p.setBrush(Qt.NoBrush)
    p.setPen(QPen(SCISSORS, 2.4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    # each blade runs from one ring through the pivot to the opposite tip
    p.drawLine(QPointF(top.x() + ring * 0.7, top.y() + ring * 0.7), tip_down)
    p.drawLine(QPointF(bottom.x() + ring * 0.7, bottom.y() - ring * 0.7), tip_up)
    p.setPen(QPen(SCISSORS, 2.0))
    p.drawEllipse(top, ring, ring)
    p.drawEllipse(bottom, ring, ring)
    p.setBrush(SCISSORS)
    p.setPen(Qt.NoPen)
    p.drawEllipse(pivot, 1.8, 1.8)
