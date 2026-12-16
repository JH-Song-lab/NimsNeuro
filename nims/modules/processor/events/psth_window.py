"""Window of the PSTH block (double-click the block): its settings on the left, on the right the spikes of
one unit around the events — the raster on top (one row per trial = event, a tick per spike, coloured by
event label) and the firing rate histogram below (Hz), time 0 = the event, a dashed line there.

The Unit box picks the unit drawn, the Label box shows only the trials of one event label ("all" = every
trial; with several labels and "all", the histogram also has one line per label over the bars). These two
only change the drawing. Every block setting (window, bin size, units, labels …) recomputes the block and
the plots follow at once; the unit / label choice is kept when it still exists. The line under the boxes
gives the trials, spikes, bin size and mean rate of what is shown.
The spike times come attached to the block's table (PsthView, nims/modules/processor/events/psth.py).
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QSplitter, QVBoxLayout, QWidget

from nims.api.gui import (TIME_EVENT, SettingsPlotWindow, channel_color, controls_row, keep_choice, link_time_axis,
                          register_window)
from nims.modules.processor.events.psth import BLOCK_NAME, PsthView

MAX_TICKS = 300_000   # raster ticks drawn
ALL = "all"


@register_window(BLOCK_NAME)
class PsthWindow(SettingsPlotWindow):
    order = ["before", "after", "bin_ms", "labels", "split_labels", "units", "unit_mode", "reject_bad", "rows"]

    def build_plot(self, panel: QWidget):
        dash = pg.mkPen((120, 120, 120), style=Qt.DashLine)
        self.raster = pg.PlotWidget()
        self.raster.setLabel("left", "Trial")
        self.raster.setTitle("Raster")
        self.raster.addLine(x=0, pen=dash)
        self.raster.invertY(True)
        self.hist = pg.PlotWidget()
        self.hist.setTitle("PSTH")
        self.hist.setLabel("left", "Rate", units="Hz")
        self.hist.setLabel("bottom", "Time from event", units="s")
        link_time_axis(self.hist, TIME_EVENT)   # Link time (window header); the raster follows
        self.hist.setXLink(self.raster)
        self.hist.addLine(x=0, pen=dash)
        self.legend = self.hist.addLegend(offset=(-10, 10))
        self.items: list = []
        self.unit_combo = QComboBox()
        self.unit_combo.setMinimumContentsLength(8)
        self.unit_combo.currentIndexChanged.connect(lambda *_: self.redraw())
        self.label_combo = QComboBox()
        self.label_combo.setMinimumContentsLength(8)
        self.label_combo.currentIndexChanged.connect(lambda *_: self.redraw())
        plots = QSplitter(Qt.Vertical)
        plots.addWidget(self.raster)
        plots.addWidget(self.hist)
        plots.setSizes([420, 280])
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(4, 0, 4, 4)
        lay.addLayout(controls_row("Unit", self.unit_combo, "Label", self.label_combo))
        lay.addWidget(self.info)
        lay.addWidget(plots, 1)

    def chosen_labels(self) -> list[str] | None:
        return None if self.label_combo.currentIndex() <= 0 else [self.label_combo.currentText()]

    def _clear(self):
        for plot, item in self.items:
            plot.removeItem(item)
        self.items = []
        self.legend.clear()

    def draw(self, view):
        if not hasattr(self, "raster"):
            return
        self._clear()
        if not isinstance(view, PsthView) or not view.n_units or len(view.bin_edges) < 2:
            self.info.setText("no units" if isinstance(view, PsthView) else "waiting for the result…")
            return
        keep_choice(self.unit_combo, list(view.units))
        keep_choice(self.label_combo, [ALL] + view.labels())
        u = self.unit_combo.currentIndex()
        labels = self.chosen_labels()
        trials = view.trials_of(labels)
        row_of = np.full(view.n_trials, -1)
        row_of[trials] = np.arange(len(trials))
        trial, t = view.spikes_of(u, labels)
        names = view.labels()
        n_lab = max(len(names), 1)
        label_of_trial = np.array([names.index(s) for s in view.trial_labels], int)
        # raster: one tick per spike, a colour per event label
        for k, name in enumerate(names):
            m = label_of_trial[trial] == k
            if not m.any():
                continue
            tt, rr = t[m][:MAX_TICKS], row_of[trial[m]][:MAX_TICKS]
            x = np.repeat(tt, 3)
            y = np.column_stack([rr - 0.4, rr + 0.4, np.full(len(rr), np.nan)]).ravel()
            item = pg.PlotDataItem(x, y, pen=pg.mkPen(channel_color(k, n_lab), width=1.5), connect="finite",
                                   name=name or "(no label)")
            self.raster.addItem(item)
            self.items.append((self.raster, item))
        edges = view.bin_edges
        self.raster.setYRange(-0.5, max(len(trials), 1) - 0.5, padding=0.02)
        self.raster.setXRange(float(edges[0]), float(edges[-1]), padding=0.01)
        # histogram: bars of the chosen trials, plus one line per label when "all" has several labels
        rate = view.rate(u, labels)
        bars = pg.BarGraphItem(x0=edges[:-1], x1=edges[1:], y0=0, height=rate,
                               brush=pg.mkBrush(30, 136, 229, 140), pen=pg.mkPen(30, 136, 229))
        self.hist.addItem(bars)
        self.items.append((self.hist, bars))
        if labels is None and len(names) > 1:
            centers = (edges[:-1] + edges[1:]) / 2
            for k, name in enumerate(names):
                line = pg.PlotDataItem(centers, view.rate(u, [name]), pen=pg.mkPen(channel_color(k, n_lab), width=2),
                                       name=name or "(no label)")
                self.hist.addItem(line)
                self.items.append((self.hist, line))
        self.hist.enableAutoRange(axis="y")
        counts, n = view.histogram(u, labels)
        span = float(edges[-1] - edges[0])
        self.raster.setTitle(f"Raster — unit {view.units[u]}")
        self.info.setText(f"{n} trials · {int(counts.sum())} spikes · bin {view.bin_size * 1e3:g} ms · "
                          f"mean {counts.sum() / (n * span) if n and span else 0:.2f} Hz")
