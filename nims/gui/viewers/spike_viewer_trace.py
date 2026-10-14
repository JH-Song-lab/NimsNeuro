"""Spike Viewer part: single-channel trace with draggable threshold lines and spike boxes.

Legacy nSingleChannelWidget (plot + horizontal scrollbar) with ThresholdLine (upThresholdLine_single /
dnThresholdLine_single) and SpikeRegionItem boxes (blue, or coloured by cluster after clustering).
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QVBoxLayout, QWidget

from .. import plot_theme
from ..scopes.plot_helpers import ScrollPlot, channel_color

SPIKE_BRUSH = QColor(0, 100, 255, 80)     # legacy SpikeRegionItem colour


class ThresholdLine(pg.InfiniteLine):
    """Legacy ThresholdLine: horizontal, faint dark grey (white plots), strong on hover, draggable."""

    def __init__(self, name: str):
        super().__init__(angle=0, movable=True, pen=pg.mkPen(QColor(38, 50, 56, 150), width=1),
                         hoverPen=pg.mkPen(QColor(plot_theme.DARK), width=2))
        self.name = name
        self.label = pg.InfLineLabel(self, text="", position=0.03, anchors=[(0, 1), (0, 1)],
                                     color=plot_theme.DARK)
        self.sigPositionChanged.connect(lambda *_: self._relabel())

    def _relabel(self):
        self.label.setText(f"{self.name}: {self.value():.1f} µV")

    def set_value_quietly(self, v: float):
        """Move the line without emitting a drag-finished signal (and not while the user drags it)."""
        if self.moving:
            return
        self.blockSignals(True)
        self.setValue(v)
        self.blockSignals(False)
        self._relabel()


class SpikeTrace(QWidget):
    thresholdMoved = Signal(str, float)      # "high"/"low", value — while dragging
    thresholdFinished = Signal(str, float)   # drag released → write the parameter

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scroll_plot = ScrollPlot(0.0, 1.0, window=10.0)
        self.plot = self.scroll_plot.plot
        self.plot.setLabel("left", "Amplitude (µV)")
        self.plot.setLabel("bottom", "Time", units="s")
        self.curve = self.plot.plot([], [])
        self.lines = {"high": ThresholdLine("High"), "low": ThresholdLine("Low")}
        for key, line in self.lines.items():
            line.setZValue(20)
            line.sigPositionChanged.connect(lambda l, k=key: self.thresholdMoved.emit(k, float(l.value())))
            line.sigPositionChangeFinished.connect(lambda l, k=key: self.thresholdFinished.emit(k, float(l.value())))
        self.box_items: list[pg.BarGraphItem] = []
        self.bad_items: list[pg.LinearRegionItem] = []
        self.y_extent = (-1.0, 1.0)
        self._extent = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.scroll_plot)

    # trace --------------------------------------------------------------------
    def set_trace(self, t: np.ndarray, y: np.ndarray, color_index: int = 0, n_colors: int = 1):
        self.curve.setData(t, y, pen=pg.mkPen(channel_color(color_index, n_colors)))
        if len(y):
            lo, hi = float(np.nanmin(y)), float(np.nanmax(y))
            self.y_extent = (lo, hi) if hi > lo else (lo - 1, hi + 1)
        extent = (float(t[0]), float(t[-1])) if len(t) else (0.0, 1.0)
        if extent != self._extent:  # new time base: reset the scrollbar and view (keep it otherwise)
            self._extent = extent
            sp = self.scroll_plot
            sp.x_min, sp.x_max = extent
            self.plot.setLimits(xMin=extent[0], xMax=extent[1])
            self.plot.setXRange(extent[0], min(extent[1], extent[0] + 10.0), padding=0)
        self.plot.enableAutoRange(axis="y")

    def set_bad_intervals(self, intervals):
        for it in self.bad_items:
            self.plot.removeItem(it)
        self.bad_items = []
        for a, b in intervals:
            it = plot_theme.artifact_region(a, b)
            it.setZValue(-20)
            self.plot.addItem(it)
            self.bad_items.append(it)

    # thresholds ----------------------------------------------------------------
    def set_thresholds(self, mode: str, high: float, low: float):
        """Lines at high / low µV; a NaN value (noise σ not known yet, or not recorded) hides its line."""
        values = {"high": high, "low": low}
        shown = {"high": mode in ("High", "Both"), "low": mode in ("Low", "Both")}
        shown = {k: on and values[k] is not None and np.isfinite(values[k]) for k, on in shown.items()}
        for key, line in self.lines.items():
            if shown[key]:
                if line.scene() is None:
                    self.plot.addItem(line, ignoreBounds=True)
                line.set_value_quietly(values[key])
            elif line.scene() is not None:
                self.plot.removeItem(line)

    # spike boxes ---------------------------------------------------------------
    def set_spikes(self, starts: np.ndarray, ends: np.ndarray, labels: np.ndarray | None = None):
        """Boxes over [start, end] (s); with labels (>= 0) they are coloured by cluster."""
        for it in self.box_items:
            self.plot.removeItem(it)
        self.box_items = []
        if len(starts) == 0:
            return
        lo, hi = self.y_extent
        pad = 0.05 * (hi - lo)
        groups = [(None, np.ones(len(starts), bool))]
        if labels is not None and len(labels) and labels.max() >= 0:
            n_k = int(labels.max()) + 1
            groups = [(k, labels == k) for k in range(-1, n_k)]
        for k, m in groups:
            if not m.any():
                continue
            if k is None or k < 0:
                brush = SPIKE_BRUSH
            else:
                brush = channel_color(k, n_k, alpha=80)   # legacy: pg.intColor(k, hues=n_clusters), alpha 80
            item = pg.BarGraphItem(x0=starts[m], width=(ends - starts)[m], y0=lo - pad, height=hi - lo + 2 * pad,
                                   brush=brush, pen=pg.mkPen(None))
            item.setZValue(-10)
            self.plot.addItem(item, ignoreBounds=True)
            self.box_items.append(item)
