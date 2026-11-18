"""Spike Curation part: checks of the picked units.

Correlograms  ISI histogram and autocorrelogram of the first picked unit (the refractory period shaded),
              and the cross-correlogram of the first two when two units are picked (a dip at 0 like an
              autocorrelogram suggests one neuron split in two → Merge).
Window: how far the histograms reach (ms). "Auto" fits the unit: a few times its median interval, so a slowly
firing unit (intervals of 100 ms and more) is not an empty plot; the bins are 1 / 100 of the window
(windowChanged; kept in the block). The raw trace around spikes is the strip over the window
(spike_curation_strip.py).
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from nims.modlib.internal.spike.correlogram import correlogram, isi_histogram

from nims.framework.gui import plot_theme
from nims.modlib.internal.windows.spike_curation_views import unit_color

WINDOWS_MS = (20, 50, 100, 200, 500, 1000, 2000)
AUTO_FACTOR = 3          # Auto: the window covers this many median intervals


def auto_window(t: np.ndarray) -> int:
    """The window (ms) for spike times t (s): the smallest of WINDOWS_MS (from 50) covering a few intervals."""
    if len(t) < 2:
        return 50
    want = AUTO_FACTOR * float(np.median(np.diff(np.sort(t)))) * 1000
    return next((w for w in WINDOWS_MS if w >= 50 and w >= want), WINDOWS_MS[-1])


def _bars(plot, x, h, width, color):
    plot.addItem(pg.BarGraphItem(x=x, height=h, width=width, brush=pg.mkBrush(color), pen=pg.mkPen(None)))


class Correlograms(QWidget):
    windowChanged = Signal(int)     # ms, 0 = automatic

    def __init__(self, parent=None):
        super().__init__(parent)
        self.colors: dict = {}      # the user's unit colours {"3": "#rrggbb"}
        self.isi = pg.PlotWidget(title="ISI")
        self.acg = pg.PlotWidget(title="Autocorrelogram")
        self.ccg = pg.PlotWidget(title="Cross-correlogram")
        for p in (self.isi, self.acg, self.ccg):
            p.setMenuEnabled(False)
            p.setLabel("bottom", "ms")
            p.setMinimumHeight(90)
        self.window_box = QComboBox()
        self.window_box.addItem("Auto", 0)
        for w in WINDOWS_MS:
            self.window_box.addItem(f"{w} ms", w)
        self.window_box.setToolTip("How far the ISI histogram and the correlograms reach. Auto: a few times the "
                                   "unit's median interval")
        self.window_box.currentIndexChanged.connect(lambda _: self.windowChanged.emit(self.window_ms()))
        self.info = QLabel("Pick a unit (two units: cross-correlogram).")
        self.info.setStyleSheet("color:#607d8b;")
        self.info.setWordWrap(True)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel("Window"))
        row.addWidget(self.window_box)
        row.addStretch()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.addLayout(row)
        lay.addWidget(self.info)
        lay.addWidget(self.isi)
        lay.addWidget(self.acg)
        lay.addWidget(self.ccg)

    def window_ms(self) -> int:
        return int(self.window_box.currentData() or 0)

    def set_window(self, ms: int):
        """0 = Auto; does not emit windowChanged."""
        i = self.window_box.findData(int(ms or 0))
        self.window_box.blockSignals(True)
        self.window_box.setCurrentIndex(max(i, 0))
        self.window_box.blockSignals(False)

    def show_units(self, c, units: list, refractory_ms: float):
        """units: [(channel, label)] — the first one (two: their cross-correlogram)."""
        for p in (self.isi, self.acg, self.ccg):
            p.plotItem.clear()
        self.ccg.setVisible(len(units) >= 2)
        if c is None or not units:
            self.info.setText("Pick a unit (two units: cross-correlogram).")
            return

        def times(u):
            ch, k = u
            m = (c.spike_channel == ch) & (c.labels == k)
            return np.sort(c.peak_index[m]) / c.fs

        def colour(u):
            ch, k = u
            lab = c.labels[c.spike_channel == ch]
            return unit_color(k, max(int(lab.max()) + 1, 1) if len(lab) else 1, 200, self.colors)

        t1 = times(units[0])
        win = self.window_ms() or auto_window(t1)
        isi_bin, cg_bin = win / 100, win / 50
        edges, counts = isi_histogram(t1, bin_ms=isi_bin, max_ms=win)
        for p in (self.isi, self.acg):
            p.addItem(pg.LinearRegionItem((-refractory_ms, refractory_ms) if p is self.acg else (0, refractory_ms),
                                          movable=False, brush=pg.mkBrush(229, 57, 53, 40), pen=pg.mkPen(None)))
        _bars(self.isi, edges + isi_bin / 2, counts, isi_bin, colour(units[0]))
        centres, acg = correlogram(t1, bin_ms=cg_bin, window_ms=win)
        _bars(self.acg, centres, acg, cg_bin, colour(units[0]))
        self.isi.setXRange(0, win, padding=0.02)
        self.acg.setXRange(-win, win, padding=0.02)
        viol = int((np.diff(t1) < refractory_ms / 1000).sum()) if len(t1) > 1 else 0
        auto = "" if self.window_ms() else " (auto)"
        text = (f"Ch {units[0][0]} unit {units[0][1]}: {len(t1)} spikes, {viol} ISI < {refractory_ms:g} ms · "
                f"window {win:g} ms{auto}")
        if len(t1) > 1 and not counts.sum():
            text += f" — every interval is longer than {win:g} ms: choose a longer window"
        if len(units) >= 2:
            t2 = times(units[1])
            centres, ccg = correlogram(t1, t2, bin_ms=cg_bin, window_ms=win)
            _bars(self.ccg, centres, ccg, cg_bin, plot_theme.DARK)
            self.ccg.setXRange(-win, win, padding=0.02)
            self.ccg.setTitle(f"Cross-correlogram: unit {units[0][1]} × ch {units[1][0]} unit {units[1][1]}")
        self.info.setText(text)
