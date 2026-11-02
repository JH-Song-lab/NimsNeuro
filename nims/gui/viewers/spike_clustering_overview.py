"""Spike Clustering part: every channel's clusters at a glance — cluster average ± SEM per channel.

One small plot per electrode, laid out like the probe (Probe layout ▸ Edit… makes a layout); grid rows and
columns without any recorded channel are left out. Each cluster
is its average waveform (mean or median, nims/analysis/spike/waveform_stats.py) with a shaded ± SEM band in
the cluster's colour; a channel that is not clustered shows all its spikes' average in grey. Colours, line
width and band opacity follow the window's Lines & colours (spike_clustering_style.py). "Same y-range"
makes the channels comparable. Clicking a plot makes that channel current. The mouse wheel zooms and a drag
pans: every plot follows (time always; amplitude too with "Same y-range"), and the view stays while the data
change. Fit shows everything again. A double click opens that channel (channelOpened).
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QCheckBox, QComboBox, QGridLayout, QPushButton, QVBoxLayout, QWidget

from nims.analysis.spike.waveform_stats import average_waveform
from nims.data import ClusterData
from nims.data.probe import row_grid

from ..probes import LayoutPicker
from ..scopes.plot_helpers import controls_row
from .spike_clustering_style import ClusterStyle, default_style

BG, BG_EMPTY, BG_SELECTED = "#ffffff", "#eceff1", "#e3f2fd"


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


def draw_averages(plot: pg.PlotItem, t_ms: np.ndarray, rows, style: ClusterStyle):
    """Average lines with ± SE bands on `plot` (cluster colours; grey for not clustered)."""
    for k, c, se, _ in rows:
        if style.band_opacity > 0:
            upper = pg.PlotDataItem(t_ms, c + se, pen=pg.mkPen(None))
            lower = pg.PlotDataItem(t_ms, c - se, pen=pg.mkPen(None))
            plot.addItem(upper)
            plot.addItem(lower)
            plot.addItem(pg.FillBetweenItem(upper, lower, brush=style.band_brush(k)))
        plot.plot(t_ms, c, pen=pg.mkPen(style.color(k), width=style.overview_width))


class MeanPlot(pg.PlotWidget):
    """One channel: a click makes it current, a double click opens it, the wheel / a drag zoom and pan."""

    def __init__(self, on_click, on_zoom=None, on_open=None, parent=None):
        super().__init__(parent=parent)
        self.on_click, self.on_zoom, self.on_open = on_click, on_zoom, on_open
        self.channel_id = None
        self.hideAxis("bottom")
        self.hideAxis("left")
        self.setMenuEnabled(False)
        self.setMinimumSize(60, 45)
        self.setAntialiasing(True)
        self.scene().sigMouseClicked.connect(self._clicked)     # clicks only: a drag pans
        self.plotItem.getViewBox().sigRangeChangedManually.connect(lambda *_: self.on_zoom and self.on_zoom())

    def _clicked(self, ev):
        if ev.button() != Qt.LeftButton:
            return
        if ev.double():
            if self.on_open and self.channel_id is not None:
                self.on_open(self.channel_id)
        elif self.channel_id is not None:
            self.on_click(self.channel_id)


class MeansOverview(QWidget):
    channelClicked = Signal(object)
    channelOpened = Signal(object)       # double click: show this channel's clusters
    statChanged = Signal(str)

    def __init__(self, stats: list[str], parent=None):
        super().__init__(parent)
        self.data = None
        self.channels: list = []
        self.labels: dict = {}
        self.current = None
        self.stat = stats[0]
        self.style_ = default_style()
        self.picker = LayoutPicker()
        self.picker.changed.connect(self._rebuild)
        self.stat_box = QComboBox()
        self.stat_box.addItems(stats)
        self.stat_box.currentTextChanged.connect(self._stat_changed)
        self.shared_y = QCheckBox("Same y-range")
        self.shared_y.setChecked(True)
        self.shared_y.toggled.connect(lambda _: self.fit())
        self.fit_button = QPushButton("Fit")
        self.fit_button.setToolTip("Show the whole of every average again (after zooming with the wheel)")
        self.fit_button.clicked.connect(self.fit)
        self.zoomed = False      # the user zoomed / panned: keep that view while the data change
        self.grid_widget = QWidget()
        self.grid = QGridLayout(self.grid_widget)
        self.grid.setSpacing(1)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.plots: list[MeanPlot] = []
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.addLayout(controls_row(self.picker, "Show", self.stat_box, self.shared_y, self.fit_button))
        lay.addWidget(self.grid_widget, 1)

    def set_data(self, data, channels: list, labels: dict, stat: str, style: ClusterStyle | None = None):
        """data: ClusterData / SpikeData (or None); labels: {channel: text}; style: lines & colours."""
        self.data, self.labels = data, labels
        self.style_ = style or default_style()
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

    def fit(self):
        self.zoomed = False
        self._draw()

    def _zoomed(self):
        self.zoomed = True

    def _rebuild(self):
        self.zoomed = False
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
                p = MeanPlot(self.channelClicked.emit, self._zoomed, self.channelOpened.emit)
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
        live = [p for p in self.plots if p.channel_id is not None]
        for p in live[1:]:                          # zoom / pan one plot: the others follow
            p.setXLink(live[0])
            p.setYLink(live[0] if yr else None)
        for p in live:
            p.plotItem.clear()
            rs = rows_of.get(p.channel_id, [])
            n_k = len([r for r in rs if r[0] >= 0])
            name = self.labels.get(p.channel_id, str(p.channel_id))
            sub = f"{n_k} cl" if n_k else ("–" if not rs else "not clustered")
            p.setTitle(f"{name} · {sub}", size="7pt")
            if rs:
                draw_averages(p.plotItem, t_ms, rs, self.style_)
            if self.zoomed:
                continue
            if yr:
                p.setYRange(*yr, padding=0)
                p.setXRange(float(t_ms[0]), float(t_ms[-1]), padding=0.02)
            else:
                p.enableAutoRange()
        self.set_current(self.current)

    def set_current(self, ch):
        self.current = ch
        for p in self.plots:
            if p.channel_id is not None:
                p.setBackground(BG_SELECTED if p.channel_id == ch else BG)

