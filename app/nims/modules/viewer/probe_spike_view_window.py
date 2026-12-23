"""Widget of the Probe spike view block: spike waveforms of every channel laid out like the probe
(legacy "Geometric Spikes").

Each cell draws its channel's waveforms with their mean, only the mean, or the mean ± SD; "Same y-range"
makes the cells comparable. "Colour by" tints every cell by its spike count, amplitude (peak to peak of the
mean) or firing rate (white → blue, the strongest darkest; the range is written above), so the busy part of
the probe stands out. Click a cell to show that channel large on the right (its cell gets a frame).

With clusters (from Spike Clustering / Curation), "Each cluster" (on by default) draws every cluster of
a channel in its own colour with its own mean (or mean ± SD), so the units of the whole probe can be
compared at a glance; the same cluster number has the same colour on every channel (unclustered spikes
are grey). "Hide noise units" leaves out clusters curated as noise, "Hide unclustered" the grey ones.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from nims.api import ClusterData, SpikeData, row_grid
from nims.api.gui import ChannelMapPicker, NothingToShow, plot_theme, register_view
from nims.modlib.internal.plots.plot_helpers import controls_row
from nims.modlib.internal.plots.spike_plot import SpikePlot, unit_color, unit_text, unit_waves
from nims.modules.viewer.probe_spike_view import BLOCK_NAME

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
        _check(data)
        super().__init__(parent)
        self.data = data
        self.picker = ChannelMapPicker()
        self.picker.set_channels(list(data.channels), electrodes=getattr(data, "electrodes", None) or {})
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
        self.each_unit = QCheckBox("Each cluster")
        self.each_unit.setChecked(True)
        self.each_unit.setToolTip("Every cluster in its own colour with its own mean (off: one mean of all spikes)")
        self.hide_noise = QCheckBox("Hide noise units")
        self.hide_unclustered = QCheckBox("Hide unclustered")
        for box in (self.each_unit, self.hide_noise, self.hide_unclustered):
            box.toggled.connect(lambda _: self.build())
        self.unit_legend = QLabel("")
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
        lay.addLayout(controls_row(self.each_unit, self.hide_noise, self.hide_unclustered, self.unit_legend))
        lay.addLayout(body)
        self.scopes: list[_MiniScope] = []
        self.selected = None
        self.build()

    def update_data(self, data: SpikeData):
        """Live update: same channel map choice and the enlarged channel are kept."""
        _check(data)
        same_channels = list(data.channels) == list(self.data.channels)
        self.data = data
        if not same_channels:
            self.picker.set_channels(list(data.channels), electrodes=getattr(data, "electrodes", None) or {})
        self.build()
        if self.selected is not None and self.selected in data.channels:
            self.select(self.selected)

    # clusters ------------------------------------------------------------------------------------
    def clustered(self) -> bool:
        d = self.data
        return isinstance(d, ClusterData) and len(d.labels) == d.n_spikes and bool((d.labels >= 0).any())

    def by_unit(self) -> bool:
        return self.clustered() and self.each_unit.isChecked()

    def n_units(self) -> int:
        """Colours: one per cluster number used on any channel."""
        return int(self.data.labels.max()) + 1 if self.clustered() else 1

    def hidden(self, ch) -> set:
        out = {-1} if self.hide_unclustered.isChecked() else set()
        if self.hide_noise.isChecked():
            out |= {k for k in self.data.cluster_ids(ch) if self.data.group_of(ch, k) == "noise"}
        return out

    def unit_means(self, ch) -> dict:
        """{cluster: mean waveform} of a channel (with the hidden ones left out)."""
        return {k: w.mean(axis=0) for k, w in unit_waves(self.data, ch, self.hidden(ch))}

    def _means(self, ch) -> list:
        if self.by_unit():
            return list(self.unit_means(ch).values())
        m = self.data.mask(ch)
        return [self.data.waveforms[m].mean(axis=0)] if m.any() else []

    def _show_unit_controls(self):
        clustered = self.clustered()
        noise = clustered and any(str(m.get("group")) == "noise" for m in self.data.metrics)
        self.each_unit.setVisible(clustered)
        self.hide_unclustered.setVisible(clustered and bool((self.data.labels < 0).any()))
        self.hide_noise.setVisible(noise)
        if not self.by_unit():
            self.unit_legend.setText("")
            return
        n = self.n_units()
        chips = " ".join(f"<span style='color:{unit_color(k, n).name()}'>■</span> {k}" for k in range(n))
        grey = "  <span style='color:#90a4ae'>■</span> unclustered" if (self.data.labels < 0).any() else ""
        self.unit_legend.setText(f"Clusters: {chips}{grey}")

    def _y_range(self):
        """Shared range from all channel means (legacy used a fixed range from the trace spacing)."""
        lo, hi = [], []
        for ch in set(self.data.spike_channel.tolist()):
            for mean in self._means(ch):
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
            means = self._means(ch)
            return max(float(v.max() - v.min()) for v in means) if means else float("nan")
        t = d.peak_index[m] / d.fs
        span = float(t.max() - t.min()) if len(t) > 1 else 0.0
        return float(len(t) / span) if span > 0 else float("nan")

    def _draw_cell(self, scope: SpikePlot, ch):
        mode = self.cell_mode.currentText()
        if self.by_unit():
            self._draw_units(scope, ch, mode)
            return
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
        scope.text.setText(f"{round(float(mean.max() - mean.min()), 1)} {self.data.unit_of(ch)}")

    def _draw_units(self, scope: SpikePlot, ch, mode: str):
        n = self.n_units()
        if mode == LINES:
            scope.show_channel(self.data, ch, self.MAX_PER_SCOPE, title=str(ch), unit_means=True, n_units=n,
                               hide=self.hidden(ch))
            return
        scope.plotItem.clear()
        scope.setTitle(str(ch), size="8pt")
        units = unit_waves(self.data, ch, self.hidden(ch))
        if not units:
            scope.text.setText("no spikes")
            return
        t = self.data.waveform_time()
        means = {}
        for k, w in units:
            w = w.astype(np.float64)
            mean = w.mean(axis=0)
            if mode == MEAN_SD:
                sd = w.std(axis=0)
                up = pg.PlotDataItem(t, mean + sd, pen=pg.mkPen(None))
                down = pg.PlotDataItem(t, mean - sd, pen=pg.mkPen(None))
                scope.addItem(up)
                scope.addItem(down)
                scope.addItem(pg.FillBetweenItem(up, down, brush=pg.mkBrush(unit_color(k, n, 55))))
            means[k] = mean
        for k, mean in means.items():
            scope.plot(t, mean, pen=pg.mkPen(unit_color(k, n), width=1.8))
        scope.text.setText(unit_text(means, True, self.data.unit_of(ch)))

    def build(self):
        self._show_unit_controls()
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
        n = int(self.data.mask(channel_id).sum())
        if self.by_unit():
            means = self.big.show_channel(self.data, channel_id, unit_means=True, n_units=self.n_units(),
                                          hide=self.hidden(channel_id)) or {}
            units = len([k for k in means if k >= 0])
            plural = "s" if units != 1 else ""
            self.big_label.setText(f"Channel {channel_id}  —  {n} spikes, {units} cluster{plural}")
        else:
            self.big.show_channel(self.data, channel_id)
            self.big_label.setText(f"Channel {channel_id}  —  {n} spikes")


NO_WAVEFORMS = ("These spikes have no waveforms (spike times only, e.g. units read from a file): this view draws each channel's waveforms on the probe — the Firing Rate, ISI / Correlogram and Signal view blocks work with spike times.")


def _check(data):
    if not data.has_waveforms:
        raise NothingToShow(NO_WAVEFORMS)


@register_view(BLOCK_NAME, order=20)
def open_spike_geometry(data: SpikeData, title: str, parent):
    return SpikeGeometryScope(data, parent)
