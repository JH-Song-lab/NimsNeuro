"""Shared building blocks for scopes: plot with a synced scrollbar, channel picker, colours."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QScrollBar, QVBoxLayout, QWidget

from nims.data import ChannelData

from .. import plot_theme
from ..widgets.time_nav import TimeNav


def channel_color(i: int, n: int, alpha: int = 255):
    """Legacy colouring pg.intColor(index, hues=n), darkened for the white background (plot_theme)."""
    return plot_theme.channel_color(i, n, alpha)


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
    """PlotWidget with a horizontal scrollbar kept in sync with the x range (legacy nSingleChannelWidget).

    Wheel / arrow keys page through time (`nav`, nims/gui/widgets/time_nav.py)."""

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
        self.nav = TimeNav(self.plot)
        self.plot.setLimits(xMin=x_min, xMax=x_max)
        self.plot.setXRange(x_min, min(x_max, x_min + window), padding=0)

    def set_bounds(self, x_min: float, x_max: float):
        """New data extent (live update): keep the visible window where possible."""
        if (x_min, x_max) == (self.x_min, self.x_max):
            return
        self.x_min, self.x_max = x_min, x_max
        self.plot.setLimits(xMin=x_min, xMax=x_max)
        a, b = self.plot.plotItem.getViewBox().viewRange()[0]
        span = min(b - a, x_max - x_min) if x_max > x_min else 1.0
        a = min(max(a, x_min), max(x_min, x_max - span))
        self.plot.setXRange(a, a + span, padding=0)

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
        self.channels = list(data.channels)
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

    def current_channel(self):
        row = self.current_row()
        return self.channels[row] if 0 <= row < len(self.channels) else None

    def set_data(self, data: ChannelData, rows=None, labels=None) -> int:
        """New data (live update): refill the list, keep the selected channel id if it still exists.

        Does not emit the change callback; returns the selected data row."""
        keep = self.current_channel()
        self.rows = list(range(data.n_channels)) if rows is None else list(rows)
        self.channels = list(data.channels)
        self.combo.blockSignals(True)
        self.combo.clear()
        self.combo.addItems(labels if labels is not None else [data.channel_label(r) for r in self.rows])
        idx = 0
        if keep in self.channels and self.channels.index(keep) in self.rows:
            idx = self.rows.index(self.channels.index(keep))
        self.combo.setCurrentIndex(idx if self.rows else -1)
        self.combo.blockSignals(False)
        return self.current_row()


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
