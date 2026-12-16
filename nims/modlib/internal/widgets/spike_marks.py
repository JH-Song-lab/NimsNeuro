"""Spike positions over stacked traces, drawn only inside the visible time range.

A recording can hold millions of spikes; drawing one box each (BarGraphItem with a brush per box) froze the
window for seconds. SpikeMarks keeps the spikes sorted by time and, after each pan / zoom, draws only those in
view: up to BOX_LIMIT as shaded boxes over the spike window, more than that as thin tick lines (one path per
colour), which stays fast at any zoom. Colours: one per cluster (ClusterData) or the plain spike colour.

    marks = SpikeMarks(plot)
    marks.set_spikes(start_s, width_s, rows, labels=None)     # rows: the trace row of each spike
    marks.set_geometry(lambda rows: (y0, height))             # where each row sits (stacked / single trace)
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QTimer
from PySide6.QtGui import QColor

from nims.api.gui import plot_theme

SPIKE_COLOR = QColor(0, 100, 255, 80)     # legacy SpikeRegionItem colour
BOX_LIMIT = 4000
REFRESH_MS = 25


class SpikeMarks:
    def __init__(self, plot: pg.PlotWidget, z: float = 5.0):
        self.plot = plot
        self.vb = plot.plotItem.getViewBox()
        self.z = z
        self.items: list = []
        self.start = np.zeros(0)
        self.width = 0.0
        self.rows = np.zeros(0, int)
        self.labels: np.ndarray | None = None
        self.geometry = lambda rows: (np.zeros(len(rows)), np.ones(len(rows)))
        self._timer = QTimer(plot)
        self._timer.setSingleShot(True)
        self._timer.setInterval(REFRESH_MS)
        self._timer.timeout.connect(self.refresh)
        self.vb.sigXRangeChanged.connect(lambda *_: self._timer.start())

    def __len__(self):
        return len(self.start)

    def set_spikes(self, start, width: float, rows, labels=None):
        order = np.argsort(start, kind="stable")
        self.start = np.asarray(start, float)[order]
        self.width = float(width)
        self.rows = np.asarray(rows, int)[order]
        self.labels = None if labels is None else np.asarray(labels, int)[order]
        self.refresh()

    def set_geometry(self, fn):
        self.geometry = fn
        self.refresh()

    def clear(self):
        self.set_spikes(np.zeros(0), 0.0, np.zeros(0, int))

    def _color(self, k: int, hues: int, alpha: int):
        return SPIKE_COLOR if k < 0 else plot_theme.channel_color(int(k), hues, alpha=alpha)

    def refresh(self):
        for it in self.items:
            self.plot.removeItem(it)
        self.items = []
        if not len(self.start):
            return
        a, b = self.vb.viewRange()[0]
        i0 = int(np.searchsorted(self.start, a - self.width))
        i1 = int(np.searchsorted(self.start, b, side="right"))
        if i1 <= i0:
            return
        sl = slice(i0, i1)
        start, rows = self.start[sl], self.rows[sl]
        labels = self.labels[sl] if self.labels is not None else np.full(len(start), -1)
        y0, height = self.geometry(rows)
        hues = max(int(labels.max()) + 1, 6) if len(labels) else 6
        boxes = len(start) <= BOX_LIMIT
        for k in np.unique(labels):
            m = labels == k
            if boxes:
                item = pg.BarGraphItem(x0=start[m], width=np.full(int(m.sum()), self.width), y0=y0[m],
                                       height=height[m], brush=pg.mkBrush(self._color(k, hues, 110)),
                                       pen=pg.mkPen(None))
            else:   # many spikes: a tick at each spike centre, one path per colour
                xc = np.repeat(start[m] + self.width / 2, 2)
                yy = np.column_stack([y0[m], y0[m] + height[m]]).ravel()
                item = pg.PlotCurveItem(xc, yy, connect="pairs", pen=pg.mkPen(self._color(k, hues, 140), width=1))
            item.setZValue(self.z)
            self.plot.addItem(item, ignoreBounds=True)
            self.items.append(item)
