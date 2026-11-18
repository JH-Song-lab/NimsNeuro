"""Window of the Spike-triggered average block (double-click the block).

Left: the block's settings (the "Settings form": window before / after the spike, signal channels and
units ticked in lists, spike limit, baseline, …); every change goes to the block at once and the plot
follows when the block has recomputed.
Right: the average of the unit picked in the Unit box on the signal channel picked in the Channel box
(only the channels that unit was averaged on): the mean as a thick line with a band of ± 1 SEM, time 0 =
spike (dashed line). "Compare units" draws the average of every unit on that channel in its own colour,
with a legend giving the number of spikes. The line above the plot gives the unit's spikes, curation
label and peak. "Export figure…" saves the plot as shown.

The window computes nothing: the block attaches the averages to its output table (StaPlot,
nims/modules/processor/spike/spike_triggered_average.py) and the window draws them.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from nims.modules.processor.spike.spike_triggered_average import BLOCK_NAME, StaPlot

from nims.framework.gui import plot_theme
from nims.framework.gui.windows.registry import register_window
from nims.framework.gui.windows.settings_plot_window import SettingsPlotWindow

MEAN_COLOR = plot_theme.CATEGORICAL[0]


@register_window(BLOCK_NAME)
class SpikeTriggeredAverageWindow(SettingsPlotWindow):
    size = (1250, 760)

    def build_plot(self, panel: QWidget):
        self.data: StaPlot | None = None
        self.items: list = []

        self.unit_combo = QComboBox()
        self.unit_combo.setMinimumWidth(120)
        self.unit_combo.currentIndexChanged.connect(lambda *_: self._unit_changed())
        self.channel_combo = QComboBox()
        self.channel_combo.setMinimumWidth(120)
        self.channel_combo.currentIndexChanged.connect(lambda *_: self.redraw())
        self.compare_box = QCheckBox("Compare units")
        self.compare_box.setToolTip("The average of every unit on this channel, each in its own colour")
        self.compare_box.toggled.connect(self._toggle_compare)
        self.info.setWordWrap(True)
        self.plot = pg.PlotWidget()
        self.plot.setLabel("bottom", "Time from spike", units="s")
        self.plot.addLine(x=0, pen=pg.mkPen(plot_theme.DARK, style=Qt.DashLine))
        self.legend = self.plot.addLegend(offset=(-10, 10))

        controls = QHBoxLayout()
        controls.setContentsMargins(4, 2, 4, 2)
        for w in (QLabel("Unit"), self.unit_combo, QLabel("Signal channel"), self.channel_combo, self.compare_box):
            controls.addWidget(w)
        controls.addStretch()
        col = QVBoxLayout(panel)
        col.setContentsMargins(4, 0, 4, 4)
        col.addLayout(controls)
        col.addWidget(self.info)
        col.addWidget(self.plot, 1)

    # result -----------------------------------------------------------------------------------
    def draw(self, view):
        """The block's result (or None) and the display choices → the plot."""
        self.set_plot(view)

    def set_plot(self, d: StaPlot | None, why: str = "no averages"):
        self.data = d if isinstance(d, StaPlot) else None
        keep = self.unit_combo.currentText()
        self.unit_combo.blockSignals(True)
        self.unit_combo.clear()
        if self.data is not None:
            self.unit_combo.addItems(list(self.data.units))
            i = self.unit_combo.findText(keep)
            self.unit_combo.setCurrentIndex(max(i, 0) if self.data.n_units else -1)
        self.unit_combo.blockSignals(False)
        self._fill_channels()
        self._render(why)

    def _fill_channels(self):
        """The channels the current unit was averaged on (every channel when comparing units)."""
        d = self.data
        keep = self.channel_combo.currentData()
        self.channel_combo.blockSignals(True)
        self.channel_combo.clear()
        if d is not None:
            rows = list(range(len(d.channels))) if self.compare_box.isChecked() else d.rows_of(self.current_unit())
            for r in rows:
                self.channel_combo.addItem(str(d.channel_labels[r]), r)
            i = self.channel_combo.findData(keep)
            self.channel_combo.setCurrentIndex(max(i, 0) if rows else -1)
        self.channel_combo.blockSignals(False)

    def _unit_changed(self):
        self._fill_channels()
        self.redraw()

    def _toggle_compare(self, on: bool):
        self.unit_combo.setEnabled(not on)
        self._fill_channels()
        self.redraw()

    def current_unit(self) -> int:
        return self.unit_combo.currentIndex()

    def current_row(self) -> int:
        r = self.channel_combo.currentData()
        return -1 if r is None else int(r)

    # drawing --------------------------------------------------------------------------------------
    def _clear(self):
        for item in self.items:
            self.plot.removeItem(item)
        self.items = []
        self.legend.clear()

    def _add(self, item):
        self.plot.addItem(item)
        self.items.append(item)
        return item

    def _draw_unit(self, u: int, row: int, color, name: str | None = None, band: bool = True) -> bool:
        d = self.data
        mean = np.asarray(d.mean[u, row], np.float64)
        if not np.isfinite(mean).any():
            return False
        if band:
            sem = np.nan_to_num(np.asarray(d.sem[u, row], np.float64))
            lo = self._add(pg.PlotCurveItem(d.t, mean - sem, pen=pg.mkPen(None)))
            hi = self._add(pg.PlotCurveItem(d.t, mean + sem, pen=pg.mkPen(None)))
            c = pg.mkColor(color)
            c.setAlpha(60)
            self._add(pg.FillBetweenItem(lo, hi, brush=pg.mkBrush(c)))
        curve = self._add(pg.PlotCurveItem(d.t, mean, pen=pg.mkPen(color, width=2.5)))
        if name:
            self.legend.addItem(curve, name)
        return True

    def _render(self, why: str = "no averages"):
        d = self.data
        self._clear()
        row = self.current_row()
        if d is None or not d.n_units or row < 0:
            self.plot.setTitle("")
            self.info.setText(why)
            return
        channel = d.channel_labels[row]
        if self.compare_box.isChecked():
            drawn = 0
            for u, name in enumerate(d.units):
                color = plot_theme.channel_color(u, d.n_units)
                if self._draw_unit(u, row, color, f"{name} (n={int(d.n_spikes[u])})", band=False):
                    drawn += 1
            self.plot.setTitle(f"{drawn} units on channel {channel}")
            self.info.setText("")
            return
        u = self.current_unit()
        if u < 0:
            return
        self._draw_unit(u, row, MEAN_COLOR)
        text = f"{int(d.n_spikes[u])} spikes"
        if u < len(d.labels) and d.labels[u]:
            text += f" · {d.labels[u]}"
        peak, lat = d.peaks.get((u, row), (float("nan"), float("nan")))
        if np.isfinite(peak):
            text += f" · peak ({d.polarity}) {peak:.3g} at {lat * 1e3:.2f} ms"
        self.info.setText(text)
        self.plot.setTitle(f"unit {d.units[u]} · channel {channel}")
