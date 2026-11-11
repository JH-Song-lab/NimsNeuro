"""Widget of the Probe spike view block: spike waveforms of every channel laid out like the probe
(legacy "Geometric Spikes").

Each cell draws its channel's waveforms with their mean, only the mean, or the mean ± SD; "Same y-range"
makes the cells comparable. "Colour by" tints every cell by its spike count, amplitude (peak to peak of the
mean) or firing rate (white → blue, the strongest darkest; the range is written above), so the busy part of
the probe stands out. Click a cell to show that channel large on the right (its cell gets a frame).
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from nims.data import SpikeData
from nims.data.probe import row_grid
from nims.viewers.views.spike_geometry import BLOCK_NAME

from .. import plot_theme
from ..probes import LayoutPicker
from ..views.registry import register_view
from .plot_helpers import controls_row
from .spike_plot import SpikePlot

LINES, MEAN, MEAN_SD = "Lines + mean", "Mean only", "Mean ± SD"
NO_TINT, BY_COUNT, BY_AMP, BY_RATE = "(nothing)", "Spike count", "Amplitude", "Firing rate"
UNITS = {BY_COUNT: " spikes", BY_AMP: " µV", BY_RATE: " Hz"}


def tint(value: float, lo: float, hi: float) -> QColor:
    """White (lowest) to blue (highest)."""
    k = 0.0 if hi <= lo else float(np.clip((value - lo) / (hi - lo), 0, 1))
    return QColor.fromHsvF(0.58, 0.05 + 0.55 * k, 1.0 - 0.15 * k)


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
        self.picker = LayoutPicker()
        self.picker.set_channels(list(data.channels))
        self.picker.changed.connect(self.build)
        self.shared_y = QCheckBox("Same y-range")
        self.shared_y.setChecked(True)
        self.shared_y.toggled.connect(lambda _: self.build())
        self.cell_mode = QComboBox()
        self.cell_mode.addItems([LINES, MEAN, MEAN_SD])
        self.cell_mode.setToolTip("What each cell draws")
        self.cell_mode.currentIndexChanged.connect(lambda _: self.build())
        self.tint_box = QComboBox()
        self.tint_box.addItems([NO_TINT, BY_COUNT, BY_AMP, BY_RATE])
        self.tint_box.setToolTip("Tint each cell by a number of its channel")
        self.tint_box.currentIndexChanged.connect(lambda _: self.build())
        self.legend = QLabel("")
        self.legend.setStyleSheet("color:#455a64;")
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
        lay.addLayout(controls_row(self.picker, "Cells", self.cell_mode, self.shared_y, "Colour by", self.tint_box,
                                   self.legend))
        lay.addLayout(body)
        self.scopes: list[_MiniScope] = []
        self.selected = None
        self.build()

    def update_data(self, data: SpikeData):
        """Live update: same probe layout choice and the enlarged channel are kept."""
        same_channels = list(data.channels) == list(self.data.channels)
        self.data = data
        if not same_channels:
            self.picker.set_channels(list(data.channels))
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

    def channel_value(self, ch) -> float:
        """The number a cell is tinted by (NaN without spikes)."""
        d = self.data
        m = d.mask(ch)
        mode = self.tint_box.currentText()
        if not m.any():
            return float("nan")
        if mode == BY_COUNT:
            return float(m.sum())
        if mode == BY_AMP:
            mean = d.waveforms[m].mean(axis=0)
            return float(mean.max() - mean.min())
        t = d.peak_index[m] / d.fs
        span = float(t.max() - t.min()) if len(t) > 1 else 0.0
        return float(len(t) / span) if span > 0 else float("nan")

    def _draw_cell(self, scope: SpikePlot, ch):
        mode = self.cell_mode.currentText()
        if mode == LINES:
            scope.show_channel(self.data, ch, self.MAX_PER_SCOPE, title=str(ch))
            return
        scope.plotItem.clear()
        scope.setTitle(str(ch), size="8pt")
        w = self.data.waveforms[self.data.mask(ch)].astype(np.float64)
        if not len(w):
            scope.text.setText("no spikes")
            return
        t = self.data.waveform_time()
        mean = w.mean(axis=0)
        if mode == MEAN_SD:
            sd = w.std(axis=0)
            up = pg.PlotDataItem(t, mean + sd, pen=pg.mkPen(None))
            down = pg.PlotDataItem(t, mean - sd, pen=pg.mkPen(None))
            scope.addItem(up)
            scope.addItem(down)
            scope.addItem(pg.FillBetweenItem(up, down, brush=pg.mkBrush(30, 136, 229, 70)))
        scope.plot(t, mean, pen=pg.mkPen(plot_theme.DARK, width=1.8))
        scope.text.setText(f"{round(float(mean.max() - mean.min()), 1)} µV")

    def build(self):
        for s in self.scopes:
            s.setParent(None)
            s.deleteLater()
        self.scopes = []
        layout = self.picker.current()
        rows = row_grid(layout, self.data.channels)
        yr = self._y_range() if self.shared_y.isChecked() else None
        tinting = self.tint_box.currentText() != NO_TINT
        values = {ch: self.channel_value(ch) for ch in self.data.channels} if tinting else {}
        finite = [v for v in values.values() if np.isfinite(v)]
        lo, hi = (min(finite), max(finite)) if finite else (0.0, 1.0)
        for r in range(rows.shape[0]):
            for c in range(rows.shape[1]):
                scope = _MiniScope(self.select)
                row = int(rows[r, c])
                if row >= 0:
                    ch = self.data.channels[row]
                    scope.channel_id = ch
                    self._draw_cell(scope, ch)
                    if yr:
                        scope.setYRange(*yr, padding=0)
                    if tinting and np.isfinite(values.get(ch, np.nan)):
                        scope.setBackground(tint(values[ch], lo, hi))
                else:
                    scope.setBackground("#eceff1")
                self.grid.addWidget(scope, r, c)
                self.scopes.append(scope)
        unit = UNITS.get(self.tint_box.currentText(), "")
        self.legend.setText(f"white {lo:.3g}{unit} → blue {hi:.3g}{unit}" if tinting and finite else "")
        self._frame()

    def _frame(self):
        for s in self.scopes:
            on = s.channel_id is not None and s.channel_id == self.selected
            s.setStyleSheet("border: 2px solid #1e88e5;" if on else "")

    def select(self, channel_id):
        self.selected = channel_id
        self._frame()
        self.big.show_channel(self.data, channel_id)
        n = int(self.data.mask(channel_id).sum())
        self.big_label.setText(f"Channel {channel_id}  —  {n} spikes")


@register_view(BLOCK_NAME, order=20)
def open_spike_geometry(data: SpikeData, title: str, parent):
    return SpikeGeometryScope(data, parent)
