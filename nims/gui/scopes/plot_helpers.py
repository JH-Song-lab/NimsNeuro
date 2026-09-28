"""Shared building blocks for scopes: plot with a synced scrollbar, channel picker, colours."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QScrollBar, QVBoxLayout, QWidget

from nims.data import ChannelData


def channel_color(i: int, n: int, alpha: int = 255):
    """Legacy colouring: pg.intColor(index, hues=n)."""
    return pg.intColor(i, hues=max(n, 1), alpha=alpha)


def fast_plot(plot: pg.PlotWidget):
    """Legacy plot settings for long signals: peak downsampling + clip to view."""
    plot.plotItem.setDownsampling(ds=True, auto=True, mode="peak")
    plot.plotItem.setClipToView(True)


def snippets_path(t: np.ndarray, waves: np.ndarray):
    """Many equal-length curves as one NaN-separated line (fast to draw)."""
    if len(waves) == 0:
        return np.zeros(0), np.zeros(0)
    n = len(t)
    x = np.tile(np.append(t, np.nan), len(waves))
    y = np.hstack([waves, np.full((len(waves), 1), np.nan)]).ravel()
    return x[: len(waves) * (n + 1)], y


class ScrollPlot(QWidget):
    """PlotWidget with a horizontal scrollbar kept in sync with the x range (legacy nSingleChannelWidget)."""

    SCALE = 1000

    def __init__(self, x_min: float, x_max: float, window: float = 10.0, parent=None):
        super().__init__(parent)
        self.x_min, self.x_max = x_min, x_max
        self.plot = pg.PlotWidget()
        fast_plot(self.plot)
        self.scroll = QScrollBar(Qt.Horizontal)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.plot)
        lay.addWidget(self.scroll)
        self.plot.plotItem.sigXRangeChanged.connect(self._x_changed)
        self.scroll.valueChanged.connect(self._scrolled)
        self.plot.setLimits(xMin=x_min, xMax=x_max)
        self.plot.setXRange(x_min, min(x_max, x_min + window), padding=0)

    def _x_changed(self, _vb, rng):
        a, b = rng
        span = b - a
        self.scroll.blockSignals(True)
        self.scroll.setPageStep(max(1, int(span * self.SCALE)))
        self.scroll.setRange(int(self.x_min * self.SCALE), int(max(self.x_min, self.x_max - span) * self.SCALE))
        self.scroll.setValue(int(a * self.SCALE))
        self.scroll.blockSignals(False)

    def _scrolled(self, value):
        a = value / self.SCALE
        span = self.scroll.pageStep() / self.SCALE
        self.plot.setXRange(a, a + span, padding=0)


class ChannelPicker(QWidget):
    """'Channel: [combo]' row; emits the selected data row through `changed`."""

    def __init__(self, data: ChannelData, on_change, label="Channel", parent=None, rows=None):
        super().__init__(parent)
        self.rows = list(range(data.n_channels)) if rows is None else list(rows)
        self.combo = QComboBox()
        self.combo.addItems([data.channel_label(r) for r in self.rows])
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(QLabel(label))
        lay.addWidget(self.combo)
        lay.addStretch()
        self.combo.currentIndexChanged.connect(lambda i: on_change(self.rows[i]) if i >= 0 else None)

    def current_row(self) -> int:
        return self.rows[self.combo.currentIndex()] if self.rows else -1

    def set_row(self, row: int):
        if row in self.rows:
            self.combo.setCurrentIndex(self.rows.index(row))


def controls_row(*widgets) -> QHBoxLayout:
    lay = QHBoxLayout()
    lay.setContentsMargins(4, 2, 4, 2)
    for w in widgets:
        if isinstance(w, str):
            lay.addWidget(QLabel(w))
        else:
            lay.addWidget(w)
    lay.addStretch()
    return lay
