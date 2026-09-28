"""Scope: one plot per channel in a scrolling list (legacy "Idv Channels" tab, nIdvSignalWidget).

Drag the bottom edge of a plot to change its height. Time axes are linked (optional).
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
        self.plot.plot(t, y, pen=pg.mkPen("k"))
        label = QLabel(title)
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
        t = data.time()
        self.plots = [ChannelPlot(f"Channel {data.channel_label(i)}", t, data.data[i]) for i in range(data.n_channels)]
        self.link = QCheckBox("Link time axes")
        self.link.setChecked(True)
        self.link.toggled.connect(self._link)
        container = QWidget()
        col = QVBoxLayout(container)
        col.setContentsMargins(5, 5, 5, 5)
        col.setSpacing(10)
        for p in self.plots:
            col.addWidget(p)
        col.addStretch()
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setWidget(container)
        lay = QVBoxLayout(self)
        lay.addLayout(controls_row(self.link, "Drag a plot's bottom edge to resize it"))
        lay.addWidget(area)
        self._link(True)

    def _link(self, on: bool):
        first = self.plots[0].plot if self.plots else None
        for p in self.plots[1:]:
            p.plot.setXLink(first if on else None)


@register_scope("Channels (individual)", SignalData, order=20)
def open_channels(data: SignalData, title: str, parent):
    return ChannelsScope(data, parent)
