"""Spike Clustering part: every channel's clusters at a glance — cluster average ± SEM per channel.

One small plot per electrode, laid out like the probe (Probe layout ▸ Edit… makes a layout); grid rows and
columns without any recorded channel are left out. Each cluster
is its average waveform (mean or median, nims/analysis/spike/waveform_stats.py) with a shaded ± SEM band in
the cluster's colour; a channel that is not clustered shows all its spikes' average in grey. "Same y-range"
makes the channels comparable. Clicking a plot makes that channel current.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QCheckBox, QComboBox, QGridLayout, QVBoxLayout, QWidget

from nims.analysis.spike.waveform_stats import average_waveform
from nims.data import ClusterData
from nims.data.probe import row_grid

from ..probes import LayoutPicker
from ..scopes.plot_helpers import channel_color, controls_row

BG, BG_EMPTY, BG_SELECTED = "#ffffff", "#eceff1", "#e3f2fd"
GREY = (120, 144, 156)


def cluster_averages(s, ch, stat: str) -> list[tuple[int, np.ndarray, np.ndarray, int]]:
    """[(label (-1 = not clustered), average, SE, n)] of one channel."""
    m = s.mask(ch)
    if not m.any():
        return []
    st = "median" if stat.lower().startswith("median") else "mean"
    labels = s.labels[m] if isinstance(s, ClusterData) and len(s.labels) == s.n_spikes else None
    waves = s.waveforms[m]
    if labels is None or not (labels >= 0).any():
        c, se = average_waveform(waves, st)
        return [(-1, c, se, len(waves))]
    out = []
    for k in sorted(set(labels[labels >= 0].tolist())):
        sel = labels == k
        c, se = average_waveform(waves[sel], st)
        out.append((int(k), c, se, int(sel.sum())))
    return out


def draw_averages(plot: pg.PlotItem, t_ms: np.ndarray, rows, n_k: int, width: float = 1.5):
    """Average lines with ± SE bands on `plot` (cluster colours; grey for not clustered)."""
    for k, c, se, _ in rows:
        color = GREY if k < 0 else channel_color(k, max(n_k, 1))
        qc = pg.mkColor(color)
        upper = pg.PlotDataItem(t_ms, c + se, pen=pg.mkPen(None))
        lower = pg.PlotDataItem(t_ms, c - se, pen=pg.mkPen(None))
        band = pg.FillBetweenItem(upper, lower, brush=pg.mkBrush(qc.red(), qc.green(), qc.blue(), 70))
        plot.addItem(upper)
        plot.addItem(lower)
        plot.addItem(band)
        plot.plot(t_ms, c, pen=pg.mkPen(color, width=width))


class MeanPlot(pg.PlotWidget):
    def __init__(self, on_click, parent=None):
        super().__init__(parent=parent)
        self.on_click = on_click
        self.channel_id = None
        self.hideAxis("bottom")
        self.hideAxis("left")
        self.setMenuEnabled(False)
        self.setMinimumSize(60, 45)
        self.plotItem.setMouseEnabled(False, False)
        self.setAntialiasing(True)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self.channel_id is not None:
            self.on_click(self.channel_id)
        super().mousePressEvent(e)


class MeansOverview(QWidget):
    channelClicked = Signal(object)
    statChanged = Signal(str)

    def __init__(self, stats: list[str], parent=None):
        super().__init__(parent)
        self.data = None
        self.channels: list = []
        self.labels: dict = {}
        self.current = None
        self.stat = stats[0]
        self.picker = LayoutPicker()
        self.picker.changed.connect(self._rebuild)
        self.stat_box = QComboBox()
        self.stat_box.addItems(stats)
        self.stat_box.currentTextChanged.connect(self._stat_changed)
        self.shared_y = QCheckBox("Same y-range")
        self.shared_y.setChecked(True)
        self.shared_y.toggled.connect(lambda _: self._draw())
        self.grid_widget = QWidget()
        self.grid = QGridLayout(self.grid_widget)
        self.grid.setSpacing(1)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.plots: list[MeanPlot] = []
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.addLayout(controls_row(self.picker, "Show", self.stat_box, self.shared_y))
        lay.addWidget(self.grid_widget, 1)

    def set_data(self, data, channels: list, labels: dict, stat: str):
        """data: ClusterData / SpikeData (or None); labels: {channel: text}."""
        self.data, self.labels = data, labels
        self.stat_box.blockSignals(True)
        self.stat_box.setCurrentText(stat)
        self.stat_box.blockSignals(False)
        self.stat = stat
        if list(channels) != self.channels:
            self.channels = list(channels)
            self.picker.set_channels(self.channels)
            self._rebuild()
        else:
            self._draw()

    def _stat_changed(self, text):
        self.stat = text
        self._draw()
        self.statChanged.emit(text)

    def _rebuild(self):
        for p in self.plots:
            p.setParent(None)
            p.deleteLater()
        self.plots = []
        layout = self.picker.current()
        if layout is None:
            return
        rows = row_grid(layout, self.channels)
        # leave out grid rows / columns without any recorded channel (e.g. 16 channels on a 32-site probe)
        rows = rows[(rows >= 0).any(axis=1)][:, (rows >= 0).any(axis=0)] if (rows >= 0).any() else rows
        for r in range(rows.shape[0]):
            for c in range(rows.shape[1]):
                p = MeanPlot(self.channelClicked.emit)
                row = int(rows[r, c])
                if row >= 0:
                    p.channel_id = self.channels[row]
                else:
                    p.setBackground(BG_EMPTY)
                self.grid.addWidget(p, r, c)
                self.plots.append(p)
        self._draw()

    def _draw(self):
        d = self.data
        rows_of = {}
        if d is not None:
            for p in self.plots:
                if p.channel_id is not None:
                    rows_of[p.channel_id] = cluster_averages(d, p.channel_id, self.stat)
        lo = [float((c - se).min()) for rs in rows_of.values() for _, c, se, _ in rs]
        hi = [float((c + se).max()) for rs in rows_of.values() for _, c, se, _ in rs]
        yr = None
        if self.shared_y.isChecked() and lo:
            a, b = min(lo), max(hi)
            pad = 0.1 * (b - a or 1)
            yr = (a - pad, b + pad)
        t_ms = d.waveform_time() * 1000 if d is not None else None
        for p in self.plots:
            if p.channel_id is None:
                continue
            p.plotItem.clear()
            rs = rows_of.get(p.channel_id, [])
            n_k = len([r for r in rs if r[0] >= 0])
            name = self.labels.get(p.channel_id, str(p.channel_id))
            sub = f"{n_k} cl" if n_k else ("–" if not rs else "not clustered")
            p.setTitle(f"{name} · {sub}", size="7pt")
            if rs:
                draw_averages(p.plotItem, t_ms, rs, n_k)
            if yr:
                p.setYRange(*yr, padding=0)
            else:
                p.enableAutoRange()
        self.set_current(self.current)

    def set_current(self, ch):
        self.current = ch
        for p in self.plots:
            if p.channel_id is not None:
                p.setBackground(BG_SELECTED if p.channel_id == ch else BG)

