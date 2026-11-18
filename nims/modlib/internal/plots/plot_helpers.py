"""Shared building blocks for view widgets and viewer windows: plot with a synced scrollbar, channel picker,
colours."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QScrollBar, QVBoxLayout, QWidget

from nims.framework.datatype import ChannelData

from nims.framework.gui.plot_theme import channel_color  # noqa: F401  (view widgets and viewers import it from here)
from nims.framework.gui.widgets.scrollbars import bar_range, show_range
from nims.framework.gui.widgets.time_nav import TimeNav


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


class RangeSync:
    """Plots side by side that zoom and pan together: a wheel / drag in one copies its exact range to the others.

    pyqtgraph's setXLink lines linked plots up by where they are on screen, so plots in other grid cells (or
    not laid out yet) get shifted ranges — e.g. 0 ms at the left edge instead of the middle. This copies."""

    def __init__(self):
        self.plots: list = []
        self.y = True            # also the amplitude range

    def set_plots(self, plots, y: bool = True):
        self.plots, self.y = list(plots), y
        for p in self.plots:
            if getattr(p, "_range_sync", None) is not self:
                p._range_sync = self
                p.plotItem.getViewBox().sigRangeChangedManually.connect(lambda *_, src=p: self.follow(src))

    def follow(self, src):
        if src not in self.plots:
            return
        (x0, x1), (y0, y1) = src.plotItem.getViewBox().viewRange()
        for p in self.plots:
            if p is not src:
                p.setXRange(x0, x1, padding=0)
                if self.y:
                    p.setYRange(y0, y1, padding=0)

    def set_range(self, x: tuple, y: tuple | None = None):
        """The same range on every plot (y None: each plot keeps its own amplitude range)."""
        for p in self.plots:
            p.setXRange(*x, padding=0)
            if y is not None:
                p.setYRange(*y, padding=0)


class ScrollPlot(QWidget):
    """PlotWidget with a horizontal scrollbar kept in sync with the x range (legacy nSingleChannelWidget).

    Wheel / arrow keys page through time (`nav`, nims/framework/gui/widgets/time_nav.py)."""

    SCALE = 1000

    def __init__(self, x_min: float, x_max: float, window: float = 10.0, parent=None,
                 plot: pg.PlotWidget | None = None):
        """plot: a PlotWidget of one's own (e.g. with a view box that selects), else a plain one."""
        super().__init__(parent)
        self.x_min, self.x_max = x_min, x_max
        self.plot = plot if plot is not None else pg.PlotWidget()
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
        show_range(self.scroll, *rng, self.x_min, self.x_max, self.SCALE)

    def _scrolled(self, value):
        self.plot.setXRange(*bar_range(self.scroll, value, self.SCALE), padding=0)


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
