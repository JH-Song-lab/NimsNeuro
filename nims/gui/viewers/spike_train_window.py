"""Window of the Firing Rate, ISI Histogram and Correlogram blocks (double-click the block).

Left: the block's settings (the "Settings form": bin size, window, refractory period, units ticked in a
list, …); every change goes to the block at once and the plot follows when the block has recomputed.
Right: what the block found. "One" draws the histogram of the unit (or unit pair) picked in the drop-down,
large, with its numbers above it (spikes, rate, refractory violations, …); "All (grid)" draws every unit
small, side by side, to compare them at a glance (e.g. scan all auto-correlograms for an empty refractory
dip). The refractory period is a shaded band, zero lag a dashed line, a smoothed firing rate an orange
line over the bars. "Export figure…" saves the plot(s) as shown.

The window computes nothing: the block attaches the histograms to its output table (UnitPlot,
nims/processing/spike/_train_units.py) and the window draws them (settings_plot_window.py).
"""
from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QStackedWidget, QVBoxLayout, QWidget

from nims.processing.spike._train_units import UnitPlot

from .. import plot_theme
from ..figures import hook_plot_menus
from .registry import register_window
from .settings_plot_window import SettingsPlotWindow

VIEWS = ["One", "All (grid)"]
MAX_GRID = 64
BAR_PEN = plot_theme.CATEGORICAL[0]
BAR_BRUSH = (42, 120, 214, 110)
SMOOTH_PEN = plot_theme.CATEGORICAL[1]
BAND_BRUSH = (229, 57, 53, 40)


def draw_histogram(plot: pg.PlotItem, d: UnitPlot, i: int, width: float = 1.5) -> list:
    """Bars (a filled step line), the smoothed line, the refractory band and the zero line of item `i`;
    returns the items added to `plot`."""
    items = []
    edges = d.edges
    if len(edges) < 2 or not (0 <= i < d.n_items):
        return items
    y = np.nan_to_num(np.asarray(d.values[i], np.float64), nan=0.0)
    items.append(pg.PlotDataItem(edges, y, stepMode="center", fillLevel=0, brush=pg.mkBrush(*BAR_BRUSH),
                                 pen=pg.mkPen(BAR_PEN, width=width)))
    if d.has_smooth:
        s = np.asarray(d.smooth[i], np.float64)
        items.append(pg.PlotDataItem(d.centres(), s, connect="finite", pen=pg.mkPen(SMOOTH_PEN, width=width + 0.5)))
    if d.band is not None and d.band[1] > d.band[0]:
        band = pg.LinearRegionItem(tuple(d.band), movable=False, brush=pg.mkBrush(*BAND_BRUSH), pen=pg.mkPen(None))
        band.setZValue(-10)
        items.append(band)
    if d.zero_line:
        items.append(pg.InfiniteLine(0, angle=90, pen=pg.mkPen(plot_theme.DARK, style=Qt.DashLine)))
    for it in items:
        plot.addItem(it)
    plot.setXRange(float(edges[0]), float(edges[-1]), padding=0.01)
    plot.enableAutoRange(axis="y")
    return items


class SpikeTrainWindow(SettingsPlotWindow):
    size = (1250, 760)
    order = ["kind", "bin_s", "bin_ms", "max_ms", "window_ms", "scale", "smoothing", "smooth_s", "refractory_ms",
             "part", "start", "end", "units", "pairs", "unit_mode", "reject_bad", "rows"]

    def build_plot(self, panel: QWidget):
        self.data: UnitPlot | None = None
        self.items: list = []
        self.grid_plots: list = []
        self.view_combo = QComboBox()
        self.view_combo.addItems(VIEWS)
        self.view_combo.setToolTip("One unit large, or every unit side by side")
        self.view_combo.currentIndexChanged.connect(lambda *_: self.redraw())
        self.unit_label = QLabel("Unit")
        self.unit_combo = QComboBox()
        self.unit_combo.setMinimumWidth(140)
        self.unit_combo.currentIndexChanged.connect(lambda *_: self.redraw())
        self.info.setWordWrap(True)
        self.plot = pg.PlotWidget()
        self.grid = pg.GraphicsLayoutWidget()
        self.stack = QStackedWidget()
        self.stack.addWidget(self.plot)
        self.stack.addWidget(self.grid)

        controls = QHBoxLayout()
        controls.setContentsMargins(4, 2, 4, 2)
        for w in (QLabel("View"), self.view_combo, self.unit_label, self.unit_combo):
            controls.addWidget(w)
        controls.addStretch()
        col = QVBoxLayout(panel)
        col.setContentsMargins(4, 0, 4, 4)
        col.addLayout(controls)
        col.addWidget(self.info)
        col.addWidget(self.stack, 1)

    # result -----------------------------------------------------------------------------------
    def draw(self, view):
        """The block's result (or None) and the display choices → the plot."""
        self.set_plot(view)

    def set_plot(self, d: UnitPlot | None, why: str = "no units"):
        self.data = d if isinstance(d, UnitPlot) else None
        keep = self.unit_combo.currentText()
        self.unit_combo.blockSignals(True)
        self.unit_combo.clear()
        if self.data is not None:
            self.unit_combo.addItems([str(s) for s in self.data.items])
            i = self.unit_combo.findText(keep)
            self.unit_combo.setCurrentIndex(max(i, 0))
            self.unit_label.setText("Pair" if self.data.measure == "ccg" else "Unit")
        self.unit_combo.blockSignals(False)
        self._render(why)

    def current_item(self) -> int:
        return self.unit_combo.currentIndex()

    def is_grid(self) -> bool:
        return self.view_combo.currentIndex() == 1

    # drawing --------------------------------------------------------------------------------------
    def _axis_labels(self, plot: pg.PlotItem):
        d = self.data
        plot.setLabel("bottom", d.x_label, units=d.x_units or None)
        plot.setLabel("left", d.y_label, units=d.y_units or None)

    def _clear_one(self):
        p = self.plot.getPlotItem()
        for it in self.items:
            p.removeItem(it)
        self.items = []

    def _render(self, why: str = "no units"):
        d = self.data
        grid = self.is_grid()
        self.unit_combo.setEnabled(not grid)
        self.stack.setCurrentIndex(1 if grid else 0)
        if grid:
            self._draw_grid(why)
            return
        self._clear_one()
        p = self.plot.getPlotItem()
        i = self.current_item()
        if d is None or i < 0 or not d.n_items or len(d.edges) < 2:
            p.setTitle("")
            self.info.setText(why)
            return
        p.setTitle(f"{d.title} · {d.items[i]}")
        self._axis_labels(p)
        self.items = draw_histogram(p, d, i)
        self.info.setText(d.texts[i] if i < len(d.texts) else d.items[i])

    def _draw_grid(self, why: str):
        d = self.data
        self.grid.clear()
        self.grid_plots = []
        n = min(d.n_items, MAX_GRID) if d is not None and len(d.edges) >= 2 else 0
        if not n:
            self.info.setText(why)
            return
        cols = max(1, math.ceil(math.sqrt(n)))
        for i in range(n):
            if i and i % cols == 0:
                self.grid.nextRow()
            p = self.grid.addPlot()
            label = d.labels[i] if i < len(d.labels) else ""
            p.setTitle(f"{d.items[i]} ({label})" if label else str(d.items[i]), size="8pt")
            if n > 16:
                p.hideAxis("left")
            p.setMouseEnabled(x=False, y=False)
            draw_histogram(p, d, i, width=1.0)
            self.grid_plots.append(p)
        hook_plot_menus(self)   # right-click export on the new plots
        more = f" (first {MAX_GRID} of {d.n_items})" if d.n_items > MAX_GRID else ""
        y_units = f" ({d.y_units})" if d.y_units else ""
        self.info.setText(f"{d.title}: {n} {'pairs' if d.measure == 'ccg' else 'units'}{more} · "
                          f"x: {d.x_label} ({d.x_units}) · y: {d.y_label}{y_units}")


for _name in ("Firing Rate", "ISI Histogram", "Correlogram"):
    register_window(_name)(SpikeTrainWindow)
