"""Signal Viewer "Idv Channels" tab: one plot per channel in a scrolling list (legacy nIdvSignalWidget).

Legacy behaviour kept: white plots with a black trace, 200 px high, drag a plot's bottom edge to
resize it (nIdvPlotWidget), a time scrollbar under each plot. Time axes are linked (switchable).
New data replaces the curves in place, so plot heights and the time view survive upstream changes.
On a plot: wheel / ← → move in time, Ctrl+wheel zooms, Shift+wheel scrolls the list, ↑ / ↓ go to the
plot above / below.
"""
from __future__ import annotations

import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QLabel, QScrollArea, QVBoxLayout, QWidget

from nims.data import SignalData

from ..scopes.plot_helpers import ScrollPlot, controls_row

LEGACY_HEIGHT = 200
MIN_HEIGHT = 60
BAD_PEN = pg.mkPen((170, 170, 170))


class IdvChannelPlot(QWidget):
    """One channel; the bottom 10 px is a resize handle (legacy nIdvPlotWidget)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.view = ScrollPlot(0.0, 1.0)
        self.plot = self.view.plot
        self.plot.setBackground("w")
        for ax in ("bottom", "left"):
            self.plot.plotItem.getAxis(ax).setTextPen("k")
        self.curve = self.plot.plot(pen=pg.mkPen("k"))
        self.label = QLabel()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 6)
        lay.setSpacing(0)
        lay.addWidget(self.label)
        lay.addWidget(self.view)
        self.setMinimumHeight(MIN_HEIGHT)
        self.setFixedHeight(LEGACY_HEIGHT)
        self.setMouseTracking(True)
        self._drag = None
        self.set_highlight(False)

    def set_data(self, title: str, t, y, bad: bool):
        self.label.setText(title + ("  (bad channel)" if bad else ""))
        self.curve.setData(t, y)
        self.curve.setPen(BAD_PEN if bad else pg.mkPen("k"))
        t0, t1 = (float(t[0]), float(t[-1])) if len(t) > 1 else (0.0, 1.0)
        self.view.x_min, self.view.x_max = t0, t1
        self.plot.setLimits(xMin=t0, xMax=t1)

    def set_highlight(self, on: bool):
        self.label.setStyleSheet(f"font-weight:bold; color:{'#1e88e5' if on else '#37474f'};")

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and e.position().y() >= self.height() - 10:
            self._drag = (e.globalPosition().y(), self.height())
            self.grabMouse()
            e.accept()
        else:
            super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._drag:
            y0, h0 = self._drag
            self.setFixedHeight(max(MIN_HEIGHT, int(h0 + e.globalPosition().y() - y0)))
            e.accept()
        else:
            self.setCursor(Qt.SizeVerCursor if e.position().y() >= self.height() - 10 else Qt.ArrowCursor)
            super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self._drag and e.button() == Qt.LeftButton:
            self._drag = None
            self.releaseMouse()
            e.accept()
        else:
            super().mouseReleaseEvent(e)


class IdvChannels(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.plots: list[IdvChannelPlot] = []
        self.highlighted: int | None = None
        self.link = QCheckBox("Link time axes")
        self.link.setChecked(True)
        self.link.toggled.connect(self._link)
        self.container = QWidget()
        self.col = QVBoxLayout(self.container)
        self.col.setContentsMargins(5, 5, 5, 5)
        self.col.setSpacing(10)
        self.col.addStretch()
        self.area = QScrollArea()
        self.area.setWidgetResizable(True)
        self.area.setWidget(self.container)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.addLayout(controls_row(self.link, "Drag a plot's bottom edge to resize it · wheel: time · Shift+wheel: list · "
                                   "Ctrl+wheel: zoom · ↑↓: next plot"))
        lay.addWidget(self.area)

    def set_data(self, x: SignalData):
        first = not self.plots
        view = None if first else self.plots[0].plot.viewRange()[0]
        n = x.n_channels
        while len(self.plots) > n:
            p = self.plots.pop()
            self.col.removeWidget(p)
            p.deleteLater()
        while len(self.plots) < n:
            p = IdvChannelPlot()
            p.view.nav.on_channel = lambda step, p=p: self._step_from(p, step)
            p.view.nav.on_shift_wheel = self._scroll_list
            self.col.insertWidget(len(self.plots), p)
            self.plots.append(p)
        t = x.time()
        bad = set(x.bad_channels)
        for i, p in enumerate(self.plots):
            p.set_data(f"Channel {x.channel_label(i)}", t, x.data[i], x.channels[i] in bad)
        self._link(self.link.isChecked())
        t0, t1 = (float(t[0]), float(t[-1])) if len(t) > 1 else (0.0, 1.0)
        a, b = (t0, min(t1, t0 + 10.0)) if view is None else (max(t0, view[0]), min(t1, view[1]))
        if b <= a:
            a, b = t0, min(t1, t0 + 10.0)
        targets = self.plots[:1] if self.link.isChecked() else self.plots
        for p in targets:
            p.plot.setXRange(a, b, padding=0)
        self.show_row(self.highlighted, scroll=False)

    def _scroll_list(self, notches: float):
        bar = self.area.verticalScrollBar()
        bar.setValue(bar.value() - int(notches * bar.singleStep() * 3))

    def _step_from(self, plot: IdvChannelPlot, step: int):
        """↑ / ↓: give the keys to the plot above / below and scroll it into view."""
        i = self.plots.index(plot) + step
        if 0 <= i < len(self.plots):
            self.plots[i].plot.setFocus()
            self.area.ensureWidgetVisible(self.plots[i], 0, 20)

    def _link(self, on: bool):
        first = self.plots[0].plot if self.plots else None
        for p in self.plots[1:]:
            p.plot.setXLink(first if on else None)

    def show_row(self, row: int | None, scroll: bool = True):
        """Highlight the selected channel's title and scroll it into view."""
        self.highlighted = row
        for i, p in enumerate(self.plots):
            p.set_highlight(i == row)
        if scroll and row is not None and 0 <= row < len(self.plots):
            self.area.ensureWidgetVisible(self.plots[row], 0, 20)
