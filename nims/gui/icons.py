"""Toolbar icons drawn with QPainter (no image assets needed)."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap, QPolygonF

S = 64
INK = QColor("#37474f")
ACCENT = QColor("#1e88e5")
GREEN = QColor("#43a047")
RED = QColor("#e53935")
ORANGE = QColor("#fb8c00")


def _icon(draw) -> QIcon:
    pm = QPixmap(S, S)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    draw(p)
    p.end()
    return QIcon(pm)


def _pen(c=INK, w=5.0):
    pen = QPen(c, w)
    pen.setJoinStyle(Qt.RoundJoin)
    pen.setCapStyle(Qt.RoundCap)
    return pen


def new_ws():
    def d(p):
        p.setPen(_pen())
        path = QPainterPath()
        path.moveTo(14, 6); path.lineTo(40, 6); path.lineTo(52, 18); path.lineTo(52, 58); path.lineTo(14, 58)
        path.closeSubpath()
        p.drawPath(path)
        p.setPen(_pen(GREEN, 6)); p.drawLine(33, 26, 33, 46); p.drawLine(23, 36, 43, 36)
    return _icon(d)


def open_ws():
    def d(p):
        p.setPen(_pen()); p.setBrush(QColor("#ffe082"))
        p.drawPolygon(QPolygonF([QPointF(6, 16), QPointF(24, 16), QPointF(30, 22), QPointF(58, 22),
                                 QPointF(58, 54), QPointF(6, 54)]))
    return _icon(d)


def save_ws():
    def d(p):
        p.setPen(_pen()); p.setBrush(QColor("#90caf9"))
        p.drawRoundedRect(QRectF(8, 8, 48, 48), 4, 4)
        p.setBrush(Qt.white); p.drawRect(QRectF(18, 8, 28, 16)); p.drawRect(QRectF(16, 34, 32, 22))
    return _icon(d)


def load_data():
    def d(p):
        p.setPen(_pen(ACCENT)); p.setBrush(QColor("#e3f2fd"))
        p.drawRoundedRect(QRectF(6, 12, 52, 40), 6, 6)
        p.setPen(_pen(ACCENT, 3.5))
        path = QPainterPath(QPointF(12, 34))
        for i, y in enumerate([24, 42, 20, 40, 30, 34]):
            path.lineTo(18 + i * 7, y)
        p.setBrush(Qt.NoBrush); p.drawPath(path)
    return _icon(d)


def processor():
    def d(p):
        p.setPen(_pen()); p.setBrush(QColor("#fff3e0"))
        p.drawPolygon(QPolygonF([QPointF(10, 8), QPointF(56, 32), QPointF(10, 56)]))
    return _icon(d)


def ram():
    def d(p):
        p.setPen(_pen(GREEN)); p.setBrush(QColor("#e8f5e9"))
        p.drawRect(QRectF(10, 16, 44, 32))
        for x in range(16, 52, 9):
            p.drawLine(x, 8, x, 16); p.drawLine(x, 48, x, 56)
    return _icon(d)


def save_block():
    def d(p):
        p.setPen(_pen(ORANGE)); p.setBrush(QColor("#fff3e0"))
        p.drawRoundedRect(QRectF(8, 8, 48, 48), 4, 4)
        p.setBrush(Qt.white); p.drawRect(QRectF(18, 8, 28, 14))
        p.setPen(_pen(ORANGE, 5)); p.drawLine(32, 30, 32, 48); p.drawLine(24, 40, 32, 48); p.drawLine(40, 40, 32, 48)
    return _icon(d)


def run():
    def d(p):
        p.setPen(Qt.NoPen); p.setBrush(GREEN)
        p.drawPolygon(QPolygonF([QPointF(16, 8), QPointF(56, 32), QPointF(16, 56)]))
    return _icon(d)


def run_selected():
    def d(p):
        pen = _pen(ACCENT, 3); pen.setStyle(Qt.DashLine); p.setPen(pen)
        p.drawRoundedRect(QRectF(4, 6, 56, 52), 5, 5)
        p.setPen(Qt.NoPen); p.setBrush(GREEN)
        p.drawPolygon(QPolygonF([QPointF(20, 16), QPointF(48, 32), QPointF(20, 48)]))
    return _icon(d)


def step():
    def d(p):
        p.setPen(Qt.NoPen); p.setBrush(GREEN)
        p.drawPolygon(QPolygonF([QPointF(8, 14), QPointF(38, 32), QPointF(8, 50)]))
        p.setPen(_pen(GREEN, 6)); p.drawLine(48, 12, 48, 52)
    return _icon(d)


def clear():
    def d(p):
        p.setPen(_pen(GREEN)); p.setBrush(QColor("#e8f5e9"))
        p.drawRect(QRectF(6, 18, 40, 30))
        for x in range(12, 44, 9):
            p.drawLine(x, 10, x, 18); p.drawLine(x, 48, x, 56)
        p.setPen(_pen(RED, 6)); p.drawLine(40, 34, 58, 52); p.drawLine(58, 34, 40, 52)
    return _icon(d)


def scope():
    def d(p):
        p.setPen(_pen()); p.setBrush(QColor("#263238"))
        p.drawRoundedRect(QRectF(4, 8, 56, 42), 5, 5)
        p.drawLine(24, 50, 20, 58); p.drawLine(40, 50, 44, 58)
        p.setPen(_pen(QColor("#76ff03"), 3)); p.setBrush(Qt.NoBrush)
        path = QPainterPath(QPointF(10, 30))
        for i, y in enumerate([30, 18, 42, 22, 36, 28, 30]):
            path.lineTo(10 + i * 7, y)
        p.drawPath(path)
    return _icon(d)


def log():
    def d(p):
        p.setPen(_pen(INK, 3)); p.setBrush(Qt.white)
        p.drawRoundedRect(QRectF(8, 6, 48, 52), 4, 4)
        for y in (18, 28, 38, 48):
            p.drawLine(16, y, 48 if y != 48 else 34, y)
    return _icon(d)


def stop():
    def d(p):
        p.setPen(Qt.NoPen); p.setBrush(RED); p.drawRoundedRect(QRectF(12, 12, 40, 40), 5, 5)
    return _icon(d)


def group():
    def d(p):
        pen = _pen(INK, 3.5); pen.setStyle(Qt.DashLine); p.setPen(pen)
        p.drawRoundedRect(QRectF(4, 8, 56, 48), 6, 6)
        p.setPen(_pen(INK, 3)); p.setBrush(QColor("#fff3e0"))
        p.drawPolygon(QPolygonF([QPointF(12, 20), QPointF(30, 32), QPointF(12, 44)]))
        p.drawPolygon(QPolygonF([QPointF(34, 20), QPointF(52, 32), QPointF(34, 44)]))
    return _icon(d)


def ungroup():
    def d(p):
        p.setPen(_pen(INK, 3)); p.setBrush(QColor("#fff3e0"))
        p.drawPolygon(QPolygonF([QPointF(4, 18), QPointF(24, 32), QPointF(4, 46)]))
        p.drawPolygon(QPolygonF([QPointF(40, 18), QPointF(60, 32), QPointF(40, 46)]))
        p.setPen(_pen(RED, 4)); p.drawLine(32, 10, 32, 54)
    return _icon(d)


def template_save():
    def d(p):
        pen = _pen(INK, 3.5); pen.setStyle(Qt.DashLine); p.setPen(pen)
        p.drawRoundedRect(QRectF(4, 4, 44, 36), 6, 6)
        p.setPen(_pen(ORANGE, 5)); p.drawLine(46, 30, 46, 58); p.drawLine(38, 50, 46, 58); p.drawLine(54, 50, 46, 58)
    return _icon(d)


def template_load():
    def d(p):
        pen = _pen(INK, 3.5); pen.setStyle(Qt.DashLine); p.setPen(pen)
        p.drawRoundedRect(QRectF(16, 24, 44, 36), 6, 6)
        p.setPen(_pen(ACCENT, 5)); p.drawLine(14, 4, 14, 32); p.drawLine(6, 12, 14, 4); p.drawLine(22, 12, 14, 4)
    return _icon(d)


def pack():
    def d(p):
        p.setPen(_pen()); p.setBrush(QColor("#d7ccc8"))
        p.drawRect(QRectF(8, 20, 48, 36))
        p.drawPolygon(QPolygonF([QPointF(8, 20), QPointF(16, 8), QPointF(48, 8), QPointF(56, 20)]))
        p.setPen(_pen(INK, 4)); p.drawLine(32, 8, 32, 30)
    return _icon(d)


def unpack():
    def d(p):
        p.setPen(_pen()); p.setBrush(QColor("#d7ccc8"))
        p.drawRect(QRectF(8, 28, 48, 28))
        p.setPen(_pen(ACCENT, 5)); p.drawLine(32, 4, 32, 24); p.drawLine(24, 12, 32, 4); p.drawLine(40, 12, 32, 4)
    return _icon(d)


def up():
    def d(p):
        p.setPen(_pen(INK, 6)); p.drawLine(32, 12, 32, 54); p.drawLine(16, 28, 32, 12); p.drawLine(48, 28, 32, 12)
    return _icon(d)


def fit():
    def d(p):
        p.setPen(_pen(INK, 5))
        for (x, y, dx, dy) in [(8, 8, 1, 1), (56, 8, -1, 1), (8, 56, 1, -1), (56, 56, -1, -1)]:
            p.drawLine(x, y, x + 14 * dx, y); p.drawLine(x, y, x, y + 14 * dy)
    return _icon(d)


def live():
    """Live mode: a pulse inside a ring (recompute while editing)."""
    def d(p):
        p.setPen(_pen(ACCENT, 4)); p.setBrush(QColor("#e3f2fd"))
        p.drawEllipse(QRectF(6, 6, 52, 52))
        p.setPen(_pen(RED, 4.5)); p.setBrush(Qt.NoBrush)
        path = QPainterPath(QPointF(12, 34))
        for x, y in ((22, 34), (27, 20), (34, 46), (40, 28), (44, 34), (52, 34)):
            path.lineTo(x, y)
        p.drawPath(path)
    return _icon(d)


def viewer():
    """Viewer block: a small monitor."""
    def d(p):
        p.setPen(_pen(INK, 4)); p.setBrush(QColor("#37474f"))
        p.drawRoundedRect(QRectF(6, 8, 52, 38), 5, 5)
        p.setPen(Qt.NoPen); p.setBrush(QColor("#1c313a")); p.drawRect(QRectF(11, 13, 42, 28))
        p.setBrush(INK); p.drawPolygon(QPolygonF([QPointF(26, 46), QPointF(38, 46), QPointF(44, 58), QPointF(20, 58)]))
        p.setPen(_pen(QColor("#76ff03"), 3)); p.setBrush(Qt.NoBrush)
        path = QPainterPath(QPointF(14, 28))
        for i, y in enumerate([28, 20, 36, 22, 32, 27]):
            path.lineTo(14 + i * 7, y)
        p.drawPath(path)
    return _icon(d)


def data_editor():
    """Data editor block: triangle with a pencil."""
    def d(p):
        p.setPen(_pen(QColor("#8e24aa"))); p.setBrush(QColor("#f3e5f5"))
        p.drawPolygon(QPolygonF([QPointF(6, 8), QPointF(48, 32), QPointF(6, 56)]))
        p.setPen(_pen(INK, 6)); p.drawLine(34, 56, 58, 30)
        p.setPen(_pen(ORANGE, 4)); p.drawLine(36, 54, 56, 32)
    return _icon(d)


def params():
    """Inline parameters: form rows with value boxes."""
    def d(p):
        p.setPen(_pen(INK, 3)); p.setBrush(Qt.white)
        for y in (8, 26, 44):
            p.drawLine(6, y + 6, 22, y + 6)
            p.drawRoundedRect(QRectF(28, y, 30, 12), 2, 2)
        p.setPen(_pen(ACCENT, 3)); p.drawLine(34, 30, 34, 34)
    return _icon(d)


def clear_cache():
    def d(p):
        p.setPen(_pen(ACCENT, 4)); p.setBrush(QColor("#e3f2fd"))
        p.drawEllipse(QRectF(8, 6, 40, 14)); p.drawLine(8, 13, 8, 44); p.drawLine(48, 13, 48, 44)
        p.drawArc(QRectF(8, 37, 40, 14), 180 * 16, 180 * 16)
        p.setPen(_pen(RED, 5)); p.drawLine(40, 38, 58, 56); p.drawLine(58, 38, 40, 56)
    return _icon(d)
