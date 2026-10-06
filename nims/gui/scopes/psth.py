"""Scope: PSTH + raster of one unit — spikes of every trial on top (one row per event, coloured by
event label), the firing rate histogram below (Hz), time 0 = event onset.

The unit box picks the unit, the label box shows only the trials of one event label ("all" = every
trial; with several labels and "all", the histogram shows one line per label over the bars).
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import QComboBox, QLabel, QVBoxLayout, QWidget

from nims.data.psth import PsthData

from .plot_helpers import channel_color, controls_row
from .registry import register_scope

MAX_TICKS = 300_000  # raster ticks drawn


class PsthScope(QWidget):
    def __init__(self, data: PsthData, parent=None):
        super().__init__(parent)
        self.data = data
        dash = pg.mkPen((120, 120, 120), style=pg.QtCore.Qt.DashLine)
        self.raster = pg.PlotWidget()
        self.raster.setLabel("left", "Trial")
        self.raster.addLine(x=0, pen=dash)
        self.raster.invertY(True)
        self.hist = pg.PlotWidget()
        self.hist.setLabel("left", "Rate", units="Hz")
        self.hist.setLabel("bottom", "Time from event", units="s")
        self.hist.setXLink(self.raster)
        self.hist.addLine(x=0, pen=dash)
        self.legend = self.hist.addLegend(offset=(-10, 10))
        self.items: list = []

        self.unit_combo = QComboBox()
        self.unit_combo.currentIndexChanged.connect(lambda *_: self.redraw())
        self.label_combo = QComboBox()
        self.label_combo.currentIndexChanged.connect(lambda *_: self.redraw())
        self.info = QLabel()
        self.info.setStyleSheet("color:#607d8b;")
        self._fill()

        lay = QVBoxLayout(self)
        lay.addLayout(controls_row("Unit", self.unit_combo, "Label", self.label_combo, self.info))
        lay.addWidget(self.raster, 3)
        lay.addWidget(self.hist, 2)
        self.redraw()

    def _fill(self):
        for combo, items in ((self.unit_combo, list(self.data.units)),
                             (self.label_combo, ["all"] + [s for s in self.data.labels()])):
            keep = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(items)
            i = combo.findText(keep)
            combo.setCurrentIndex(max(i, 0))
            combo.blockSignals(False)

    def update_data(self, data: PsthData):
        self.data = data
        self._fill()
        self.redraw()

    def current_unit(self) -> int:
        return self.unit_combo.currentIndex()

    def chosen_labels(self) -> list[str] | None:
        return None if self.label_combo.currentIndex() <= 0 else [self.label_combo.currentText()]

    def redraw(self):
        d = self.data
        for plot, item in self.items:
            plot.removeItem(item)
        self.items = []
        self.legend.clear()
        u = self.current_unit()
        if u < 0 or not d.n_units or len(d.bin_edges) < 2:
            self.info.setText("no units")
            return
        labels = self.chosen_labels()
        trials = d.trials_of(labels)
        row_of = np.full(d.n_trials, -1)
        row_of[trials] = np.arange(len(trials))
        trial, t = d.spikes_of(u, labels)
        names = d.labels()
        n_lab = max(len(names), 1)
        label_of_trial = np.array([names.index(s) for s in d.trial_labels], int)
        # raster: one tick per spike, a colour per event label
        for k, name in enumerate(names):
            m = label_of_trial[trial] == k
            if not m.any():
                continue
            tt, rr = t[m][:MAX_TICKS], row_of[trial[m]][:MAX_TICKS]
            x = np.repeat(tt, 3)
            y = np.column_stack([rr - 0.4, rr + 0.4, np.full(len(rr), np.nan)]).ravel()
            item = pg.PlotDataItem(x, y, pen=pg.mkPen(channel_color(k, n_lab), width=1.5), connect="finite")
            self.raster.addItem(item)
            self.items.append((self.raster, item))
        self.raster.setYRange(-0.5, max(len(trials), 1) - 0.5, padding=0.02)
        self.raster.setXRange(float(d.bin_edges[0]), float(d.bin_edges[-1]), padding=0.01)
        # histogram: bars of the chosen trials, plus one line per label when "all" has several labels
        edges = d.bin_edges
        rate = d.rate(u, labels)
        bars = pg.BarGraphItem(x0=edges[:-1], x1=edges[1:], y0=0, height=rate,
                               brush=pg.mkBrush(30, 136, 229, 140), pen=pg.mkPen(30, 136, 229))
        self.hist.addItem(bars)
        self.items.append((self.hist, bars))
        if labels is None and len(names) > 1:
            centers = (edges[:-1] + edges[1:]) / 2
            for k, name in enumerate(names):
                line = pg.PlotDataItem(centers, d.rate(u, [name]), pen=pg.mkPen(channel_color(k, n_lab), width=2),
                                       name=name or "(no label)")
                self.hist.addItem(line)
                self.items.append((self.hist, line))
        self.hist.enableAutoRange(axis="y")
        counts, n = d.histogram(u, labels)
        self.info.setText(f"{n} trials · {int(counts.sum())} spikes · bin {d.bin_size * 1e3:g} ms · "
                          f"mean {counts.sum() / (n * (edges[-1] - edges[0])) if n else 0:.2f} Hz")


@register_scope("PSTH + raster", PsthData, order=10)
def open_psth(data: PsthData, title: str, parent):
    return PsthScope(data, parent)
