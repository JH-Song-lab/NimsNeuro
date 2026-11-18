"""The little picture on a view block's monitor: what the view shows, at a glance.

    draw_screen(painter, screen_rect, icon)

icon (ProcessorSpec.icon, set by each view block): "traces" stacked channels, "epochs" overlaid trials with
their average, "events" tick rows, "spectrum" a PSD curve with a peak, "spectrogram" a time × frequency
image, "tfr" an image with the event line, "map" coloured electrode squares, "spike" overlaid spike
waveforms, "probe" small spikes laid out like a probe, "scatter" two clusters of points, "table" a grid,
"bars" bars with a box. Anything else: a plain trace.
"""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainterPath, QPen

GREEN = QColor("#76ff03")
CYAN = QColor("#4dd0e1")
AMBER = QColor("#ffca28")
PINK = QColor("#f06292")
GRID = QColor(255, 255, 255, 60)
HEAT = [QColor("#3949ab"), QColor("#1e88e5"), QColor("#26a69a"), QColor("#9ccc65"), QColor("#ffee58")]


def _wave(r: QRectF, y: float, amp: float, n: int = 9, spike_at: tuple = (4, 5)) -> QPainterPath:
    path = QPainterPath(QPointF(r.left(), y))
    for i in range(1, n + 1):
        x = r.left() + r.width() * i / n
        path.lineTo(x, y + (-1) ** i * amp * (2.6 if i in spike_at else 1.0))
    return path


def _spike(r: QRectF, x0: float, y0: float, w: float, h: float, k: float = 1.0) -> QPainterPath:
    """A spike waveform (dip then a small rebound) starting at (x0, y0)."""
    path = QPainterPath(QPointF(x0, y0))
    path.cubicTo(QPointF(x0 + w * 0.25, y0), QPointF(x0 + w * 0.3, y0 + h * k), QPointF(x0 + w * 0.42, y0 + h * k))
    path.cubicTo(QPointF(x0 + w * 0.55, y0 + h * k), QPointF(x0 + w * 0.6, y0 - h * 0.35 * k),
                 QPointF(x0 + w * 0.75, y0 - h * 0.3 * k))
    path.lineTo(x0 + w, y0)
    return path


def _heat(i: int, j: int, n_i: int, n_j: int, line: int | None = None) -> QColor:
    v = 0.5 + 0.5 * math.sin(i * 0.9 + j * 0.5) * math.cos(j * 0.35)
    if line is not None and i >= line:
        v = min(1.0, v + 0.35 * math.exp(-((j - n_j * 0.35) ** 2) / 4))
    return HEAT[min(len(HEAT) - 1, int(v * len(HEAT)))]


def draw_screen(p, screen: QRectF, icon: str):
    r = screen.adjusted(6, 5, -6, -5)
    p.setBrush(Qt.NoBrush)
    if icon == "traces":
        p.setPen(QPen(GREEN, 1.3))
        for k in range(3):
            y = r.top() + r.height() * (k + 0.5) / 3
            p.drawPath(_wave(r, y, r.height() * 0.05, spike_at=(3 + 2 * k,)))
    elif icon == "epochs":
        for k, (dy, a) in enumerate(((-2, 70), (2, 70), (0, 70))):
            c = QColor(CYAN)
            c.setAlpha(a)
            p.setPen(QPen(c, 1.0))
            p.drawPath(_spike(r, r.left(), r.center().y() + dy, r.width(), r.height() * (0.35 + 0.08 * k)))
        p.setPen(QPen(GREEN, 1.8))
        p.drawPath(_spike(r, r.left(), r.center().y(), r.width(), r.height() * 0.42))
    elif icon == "events":
        for row, color in enumerate((AMBER, CYAN, PINK)):
            y = r.top() + r.height() * (row + 0.5) / 3
            p.setPen(QPen(color, 1.6))
            for k in range(6):
                x = r.left() + r.width() * ((k * 0.17 + row * 0.07) % 1.0)
                p.drawLine(QPointF(x, y - r.height() * 0.11), QPointF(x, y + r.height() * 0.11))
    elif icon == "spectrum":
        p.setPen(QPen(GREEN, 1.6))
        path = QPainterPath()
        for k in range(41):
            f = k / 40
            y = 0.15 + 0.7 * f ** 0.45 - 0.35 * math.exp(-((f - 0.35) ** 2) / 0.004)
            pt = QPointF(r.left() + r.width() * f, r.top() + r.height() * min(0.95, y))
            path.moveTo(pt) if k == 0 else path.lineTo(pt)
        p.drawPath(path)
    elif icon in ("spectrogram", "tfr"):
        n_i, n_j = 10, 6
        line = n_i // 3 if icon == "tfr" else None
        p.setPen(Qt.NoPen)
        for i in range(n_i):
            for j in range(n_j):
                p.setBrush(_heat(i, j, n_i, n_j, line))
                p.drawRect(QRectF(r.left() + r.width() * i / n_i, r.top() + r.height() * j / n_j,
                                  r.width() / n_i + 0.5, r.height() / n_j + 0.5))
        if line is not None:
            x = r.left() + r.width() * line / n_i
            p.setPen(QPen(QColor("white"), 1.2, Qt.DashLine))
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
    elif icon == "map":
        cols, rows = 4, 3
        side = min(r.width() / cols, r.height() / rows) - 2
        x0 = r.center().x() - cols * (side + 2) / 2
        y0 = r.center().y() - rows * (side + 2) / 2
        p.setPen(Qt.NoPen)
        for i in range(cols):
            for j in range(rows):
                p.setBrush(HEAT[(i * 2 + j * 3) % len(HEAT)])
                p.drawRect(QRectF(x0 + i * (side + 2), y0 + j * (side + 2), side, side))
    elif icon == "spike":
        for k, a in enumerate((60, 60, 60, 255)):
            c = QColor(GREEN if k == 3 else CYAN)
            c.setAlpha(a)
            p.setPen(QPen(c, 1.8 if k == 3 else 1.0))
            p.drawPath(_spike(r, r.left(), r.top() + r.height() * 0.4, r.width(), r.height() * (0.45 + 0.06 * (k % 3))))
    elif icon == "probe":
        p.setPen(QPen(GREEN, 1.2))
        w, h = r.width() / 3, r.height() / 2
        for i in range(3):
            for j in range(2):
                cell = QRectF(r.left() + i * w, r.top() + j * h, w, h).adjusted(2, 2, -2, -2)
                p.drawPath(_spike(cell, cell.left(), cell.top() + cell.height() * 0.35, cell.width(),
                                  cell.height() * (0.45 if (i + j) % 2 else 0.25)))
    elif icon == "scatter":
        p.setPen(Qt.NoPen)
        for color, (cx, cy), n in ((CYAN, (0.32, 0.6), 9), (PINK, (0.7, 0.35), 8)):
            p.setBrush(color)
            for k in range(n):
                ang, rad = k * 2.4, 0.08 + 0.05 * ((k * 7) % 3)
                x = r.left() + r.width() * (cx + rad * math.cos(ang))
                y = r.top() + r.height() * (cy + rad * 1.4 * math.sin(ang))
                p.drawEllipse(QPointF(x, y), 1.8, 1.8)
    elif icon == "table":
        p.setPen(QPen(GRID, 1.0))
        p.drawRect(r)
        for k in range(1, 4):
            y = r.top() + r.height() * k / 4
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
        for k in range(1, 3):
            x = r.left() + r.width() * k / 3
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(CYAN.red(), CYAN.green(), CYAN.blue(), 110))
        p.drawRect(QRectF(r.left() + 0.5, r.top() + 0.5, r.width() - 1, r.height() / 4 - 1))
    elif icon == "bars":
        p.setPen(Qt.NoPen)
        base = r.bottom()
        for k, (hgt, color) in enumerate(((0.55, CYAN), (0.85, GREEN), (0.4, AMBER))):
            w = r.width() / 7
            x = r.left() + w * (0.6 + 2 * k)
            p.setBrush(color)
            p.drawRect(QRectF(x, base - r.height() * hgt, w * 1.2, r.height() * hgt))
    else:
        p.setPen(QPen(GREEN, 1.6))
        p.drawPath(_wave(r, r.center().y(), r.height() * 0.12))
