"""Scope: spike waveforms of every channel laid out like the probe (legacy "Geometric Spikes").

Click a small scope to show that channel large on the right.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from nims.data import SpikeData
from nims.data.probe import layouts_for, row_grid

from .plot_helpers import controls_row
from .registry import register_scope
from .spike_plot import SpikePlot


class _MiniScope(SpikePlot):
    def __init__(self, on_click, parent=None):
        super().__init__(compact=True, parent=parent)
        self.on_click = on_click
        self.channel_id = None

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self.channel_id is not None:
            self.on_click(self.channel_id)
        super().mousePressEvent(e)


class SpikeGeometryScope(QWidget):
    MAX_PER_SCOPE = 300  # small scopes draw a subset to stay responsive

    def __init__(self, data: SpikeData, parent=None):
        super().__init__(parent)
        self.data = data
        self.layouts = layouts_for(data.channels)
        self.layout_box = QComboBox()
        self.layout_box.addItems([l.name for l in self.layouts])
        self.layout_box.currentIndexChanged.connect(lambda _: self.build())
        self.shared_y = QCheckBox("Same y-range")
        self.shared_y.setChecked(True)
        self.shared_y.toggled.connect(lambda _: self.build())
        self.grid_widget = QWidget()
        self.grid = QGridLayout(self.grid_widget)
        self.grid.setSpacing(1)
        self.big = SpikePlot()
        self.big_label = QLabel("Click a channel")
        right = QVBoxLayout()
        right.addWidget(self.big_label)
        right.addWidget(self.big)
        body = QHBoxLayout()
        body.addWidget(self.grid_widget, 1)
        body.addLayout(right, 1)
        lay = QVBoxLayout(self)
        lay.addLayout(controls_row("Probe layout", self.layout_box, self.shared_y))
        lay.addLayout(body)
        self.scopes: list[_MiniScope] = []
        self.selected = None
        self.build()

    def update_data(self, data: SpikeData):
        """Live update: same probe layout choice and the enlarged channel are kept."""
        same_channels = list(data.channels) == list(self.data.channels)
        self.data = data
        if not same_channels:
            name = self.layout_box.currentText()
            self.layouts = layouts_for(data.channels)
            self.layout_box.blockSignals(True)
            self.layout_box.clear()
            self.layout_box.addItems([l.name for l in self.layouts])
            self.layout_box.setCurrentIndex(max(0, self.layout_box.findText(name)))
            self.layout_box.blockSignals(False)
        self.build()
        if self.selected is not None and self.selected in data.channels:
            self.select(self.selected)

    def _y_range(self):
        """Shared range from all channel means (legacy used a fixed range from the trace spacing)."""
        lo, hi = [], []
        for ch in set(self.data.spike_channel.tolist()):
            mean = self.data.waveforms[self.data.mask(ch)].mean(axis=0)
            lo.append(mean.min())
            hi.append(mean.max())
        if not lo:
            return None
        a, b = float(np.min(lo)), float(np.max(hi))
        pad = 0.25 * (b - a or 1)
        return a - pad, b + pad

    def build(self):
        for s in self.scopes:
            s.setParent(None)
            s.deleteLater()
        self.scopes = []
        layout = self.layouts[self.layout_box.currentIndex()]
        rows = row_grid(layout, self.data.channels)
        yr = self._y_range() if self.shared_y.isChecked() else None
        for r in range(rows.shape[0]):
            for c in range(rows.shape[1]):
                scope = _MiniScope(self.select)
                row = int(rows[r, c])
                if row >= 0:
                    ch = self.data.channels[row]
                    scope.channel_id = ch
                    scope.show_channel(self.data, ch, self.MAX_PER_SCOPE, title=str(ch))
                    if yr:
                        scope.setYRange(*yr, padding=0)
                else:
                    scope.setBackground("#202020")
                self.grid.addWidget(scope, r, c)
                self.scopes.append(scope)

    def select(self, channel_id):
        self.selected = channel_id
        self.big.show_channel(self.data, channel_id)
        n = int(self.data.mask(channel_id).sum())
        self.big_label.setText(f"Channel {channel_id}  —  {n} spikes")


@register_scope("Spike geometry (probe layout)", SpikeData, order=20)
def open_spike_geometry(data: SpikeData, title: str, parent):
    return SpikeGeometryScope(data, parent)
