"""Spike Viewer part: "Geometric Spikes" tab — one mini spike scope per electrode in probe layout.

Legacy nGeometrySpikeWidget / nComboScope (8x4 NIMS layout): each small scope shows that channel's
spikes, mean and peak-to-peak; clicking it selects the channel everywhere (legacy channelSelected).
The widgets are built once per layout and only redrawn when new spikes arrive. The layout list holds the
project's, my library's and the built-in layouts that fit the recording; Edit… opens the probe editor.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QCheckBox, QGridLayout, QVBoxLayout, QWidget

from nims.data.probe import row_grid

from ..probes import LayoutPicker
from ..scopes.plot_helpers import controls_row
from ..scopes.spike_plot import SpikePlot

BG = "#ffffff"
BG_EMPTY = "#eceff1"     # grid position without an electrode
BG_SELECTED = "#e3f2fd"


class MiniScope(SpikePlot):
    def __init__(self, on_click, parent=None):
        super().__init__(compact=True, parent=parent)
        self.on_click = on_click
        self.channel_id = None
        self.setMinimumSize(60, 45)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self.channel_id is not None:
            self.on_click(self.channel_id)
        super().mousePressEvent(e)


class GeometryGrid(QWidget):
    channelClicked = Signal(object)
    MAX_PER_SCOPE = 300  # small scopes draw a subset to stay responsive

    def __init__(self, parent=None):
        super().__init__(parent)
        self.data = None
        self.channels: list = []
        self.current = None
        self.picker = LayoutPicker()
        self.picker.changed.connect(self._rebuild)
        self.shared_y = QCheckBox("Same y-range")
        self.shared_y.setChecked(True)
        self.shared_y.toggled.connect(lambda _: self._draw())
        self.grid_widget = QWidget()
        self.grid = QGridLayout(self.grid_widget)
        self.grid.setSpacing(1)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.scopes: list[MiniScope] = []
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.addLayout(controls_row(self.picker, self.shared_y))
        lay.addWidget(self.grid_widget, 1)

    def scope_of(self, channel_id) -> MiniScope | None:
        return next((s for s in self.scopes if s.channel_id is not None and s.channel_id == channel_id), None)

    # data ---------------------------------------------------------------------
    def set_data(self, spikes, channels: list):
        """spikes: SpikeData / ClusterData (or None); channels: channel ids of the recording."""
        self.data = spikes
        if list(channels) != self.channels:
            self.channels = list(channels)
            self.picker.set_channels(self.channels)
            self._rebuild()
        else:
            self._draw()

    def set_current(self, channel_id):
        self.current = channel_id
        for s in self.scopes:
            if s.channel_id is None:
                continue
            s.setBackground(BG_SELECTED if s.channel_id == channel_id else BG)

    def _rebuild(self):
        for s in self.scopes:
            s.setParent(None)
            s.deleteLater()
        self.scopes = []
        layout = self.picker.current()
        if layout is None:
            return
        rows = row_grid(layout, self.channels)
        for r in range(rows.shape[0]):
            for c in range(rows.shape[1]):
                scope = MiniScope(self.channelClicked.emit)
                row = int(rows[r, c])
                if row >= 0:
                    scope.channel_id = self.channels[row]
                else:
                    scope.setBackground(BG_EMPTY)
                self.grid.addWidget(scope, r, c)
                self.scopes.append(scope)
        self._draw()

    def _y_range(self):
        """Shared range from all channel means (legacy used one fixed range for every scope)."""
        d = self.data
        if d is None or d.n_spikes == 0:
            return None
        lo, hi = [], []
        for ch in set(d.spike_channel.tolist()):
            mean = d.waveforms[d.mask(ch)].mean(axis=0)
            lo.append(mean.min())
            hi.append(mean.max())
        a, b = float(np.min(lo)), float(np.max(hi))
        pad = 0.25 * (b - a or 1)
        return a - pad, b + pad

    def _draw(self):
        d = self.data
        yr = self._y_range() if self.shared_y.isChecked() else None
        for s in self.scopes:
            if s.channel_id is None:
                continue
            if d is None:
                s.plotItem.clear()
                s.text.setText("")
                s.setTitle(str(s.channel_id), size="8pt")
                continue
            s.show_channel(d, s.channel_id, self.MAX_PER_SCOPE, title=str(s.channel_id))
            if yr:
                s.setYRange(*yr, padding=0)
            else:
                s.enableAutoRange()
        self.set_current(self.current)
