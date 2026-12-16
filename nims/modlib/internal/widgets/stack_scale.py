"""µV scale for stacked channels: reference lines in every channel's row, numbers on the right axis.

Each row (channel zero line at -spacing × row) gets
    a solid 0 µV line
    major lines at ±a and ±2a µV, labelled on the right axis ("+100", "−200" …)
    faint dotted minor lines at ±a/2 and ±3a/2
and the rows are separated by boundary lines (halfway between neighbouring channels) in a bluish grey.
where a is a 1-2-5 number of about 22 % of the spacing, so the lines stay inside the row (2a ≤ 0.45 × spacing)
and follow the spacing when it changes. All lines of all rows are four paths, so the scale costs nothing to draw.
"""
from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont

MAJOR_PEN = pg.mkPen(QColor(96, 125, 139, 90), width=1)
MINOR_PEN = pg.mkPen(QColor(96, 125, 139, 55), width=1, style=Qt.DotLine)
ZERO_PEN = pg.mkPen(QColor(69, 90, 100, 130), width=1)
BOUNDARY_PEN = pg.mkPen(QColor(100, 140, 190, 120), width=1)


def nice_below(v: float) -> float:
    """Largest 1-2-5 × 10^k not above v."""
    if not (v > 0 and math.isfinite(v)):
        return 1.0
    k = math.floor(math.log10(v))
    for f in (5, 2, 1):
        if f * 10 ** k <= v:
            return f * 10 ** k
    return 10 ** k


def scale_step(spacing: float) -> float:
    return nice_below(0.225 * spacing)


def _fmt(v: float) -> str:
    return "0" if v == 0 else f"{v:+g}".replace("-", "−")


class StackScale:
    def __init__(self, plot: pg.PlotWidget):
        self.plot = plot
        self.on = True
        self.major = pg.PlotCurveItem(connect="pairs", pen=MAJOR_PEN)
        self.minor = pg.PlotCurveItem(connect="pairs", pen=MINOR_PEN)
        self.zero = pg.PlotCurveItem(connect="pairs", pen=ZERO_PEN)
        self.bounds = pg.PlotCurveItem(connect="pairs", pen=BOUNDARY_PEN)
        self.items = (self.major, self.minor, self.zero, self.bounds)
        for it in self.items:
            it.setZValue(-15)
            it.nims_overlay = True        # a screen aid: figure export leaves it out (nims/framework/gui/figures/extract.py)
            plot.addItem(it, ignoreBounds=True)
        self.axis = plot.getAxis("right")
        font = QFont()
        font.setPointSize(7)
        self.axis.setStyle(tickFont=font, tickLength=3)
        self.axis.setTextPen(QColor(96, 125, 139))

    def update(self, offsets, spacing: float, t0: float, t1: float, visible: bool = True):
        """offsets: each row's zero line (y); hides everything when not visible or switched off."""
        show = visible and self.on and len(offsets) > 0 and spacing > 0
        self.plot.showAxis("right", show)
        for it in self.items:
            it.setVisible(show)
        if not show:
            return
        a = scale_step(spacing)
        offsets = np.asarray(offsets, float)
        majors = np.array([-2 * a, -a, a, 2 * a])
        minors = np.array([-1.5 * a, -0.5 * a, 0.5 * a, 1.5 * a])
        bounds = np.append(offsets + spacing / 2, offsets[-1] - spacing / 2)   # between rows, and the two ends
        for item, ys in ((self.major, (offsets[:, None] + majors[None, :]).ravel()),
                         (self.minor, (offsets[:, None] + minors[None, :]).ravel()),
                         (self.zero, offsets), (self.bounds, bounds)):
            item.setData(np.tile([t0, t1], len(ys)), np.repeat(ys, 2))
        ticks = [(float(o + v), _fmt(v)) for o in offsets for v in majors]
        self.axis.setTicks([ticks, []])

    def set_on(self, on: bool):
        self.on = bool(on)
