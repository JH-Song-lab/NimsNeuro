"""Scope: one plot per channel in a scrolling list (legacy "Idv Channels" tab, nIdvSignalWidget).

Drag the bottom edge of a plot to change its height. Time axes are linked (optional).
On a plot: wheel / ← → move in time, Ctrl+wheel zooms, Shift+wheel scrolls the list, ↑ / ↓ next plot.
"""
from __future__ import annotations

import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QLabel, QScrollArea, QVBoxLayout, QWidget

from nims.data import SignalData

from .plot_helpers import ScrollPlot, controls_row
from .registry import register_scope


class ChannelPlot(QWidget):
    """One channel; the bottom 10 px is a resize handle (legacy nIdvPlotWidget)."""

    def __init__(self, title: str, t, y, parent=None):
        super().__init__(parent)
        self.view = ScrollPlot(float(t[0]), float(t[-1]))
        self.plot = self.view.plot
        self.plot.setBackground("w")
        for ax in ("bottom", "left"):
            self.plot.plotItem.getAxis(ax).setTextPen("k")
        self.curve = self.plot.plot(t, y, pen=pg.mkPen("k"))
        label = QLabel(title)
        self.label = label
        label.setStyleSheet("font-weight:bold; color:#37474f;")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 6)
        lay.setSpacing(0)
        lay.addWidget(label)
        lay.addWidget(self.view)
        self.setMinimumHeight(60)
        self.setFixedHeight(180)
        self.setMouseTracking(True)
        self._drag = None

    def set_data(self, title: str, t, y):
        self.label.setText(title)
        self.curve.setData(t, y)
        if len(t):
            self.view.set_bounds(float(t[0]), float(t[-1]))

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
            self.setFixedHeight(max(60, int(h0 + e.globalPosition().y() - y0)))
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


class ChannelsScope(QWidget):
    def __init__(self, data: SignalData, parent=None):
        super().__init__(parent)
        self.data = data
        self.plots: list[ChannelPlot] = []
        self.link = QCheckBox("Link time axes")
        self.link.setChecked(True)
        self.link.toggled.connect(self._link)
        container = QWidget()
        self.col = QVBoxLayout(container)
        self.col.setContentsMargins(5, 5, 5, 5)
        self.col.setSpacing(10)
        self.col.addStretch()
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setWidget(container)
        self.area = area
        lay = QVBoxLayout(self)
        lay.addLayout(controls_row(self.link, "Drag a plot's bottom edge to resize it · wheel: time · Shift+wheel: list · "
                                   "Ctrl+wheel: zoom · ↑↓: next plot"))
        lay.addWidget(area)
        self._fill(data)

    def _fill(self, data: SignalData):
        for p in self.plots:
            self.col.removeWidget(p)
            p.setParent(None)
            p.deleteLater()
        t = data.time()
        self.plots = [ChannelPlot(f"Channel {data.channel_label(i)}", t, data.data[i]) for i in range(data.n_channels)]
        for i, p in enumerate(self.plots):
            self.col.insertWidget(i, p)
            p.view.nav.on_channel = lambda step, i=i: self._step_from(i, step)
            p.view.nav.on_shift_wheel = self._scroll_list
        self._link(self.link.isChecked())

    def update_data(self, data: SignalData):
        """Live update: same channel count → curves updated in place (heights and zoom kept)."""
        if data.n_channels != self.data.n_channels:
            self.data = data
            self._fill(data)
            return
        self.data = data
        t = data.time()
        for i, p in enumerate(self.plots):
            p.set_data(f"Channel {data.channel_label(i)}", t, data.data[i])

    def _scroll_list(self, notches: float):
        bar = self.area.verticalScrollBar()
        bar.setValue(bar.value() - int(notches * bar.singleStep() * 3))

    def _step_from(self, i: int, step: int):
        j = i + step
        if 0 <= j < len(self.plots):
            self.plots[j].plot.setFocus()
            self.area.ensureWidgetVisible(self.plots[j], 0, 20)

    def _link(self, on: bool):
        first = self.plots[0].plot if self.plots else None
        for p in self.plots[1:]:
            p.plot.setXLink(first if on else None)


@register_scope("Channels (individual)", SignalData, order=20)
def open_channels(data: SignalData, title: str, parent):
    return ChannelsScope(data, parent)
