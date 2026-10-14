"""Spike Curation part: checks of the picked units, and the raw trace around a spike.

Correlograms  ISI histogram and autocorrelogram of the first picked unit (the refractory period shaded),
              and the cross-correlogram of the first two when two units are picked (a dip at 0 like an
              autocorrelogram suggests one neuron split in two → Merge).
RawTrace      the recording (the block's optional "signal" input) around the last picked spike: the spike
              in black, the other spikes of the channel as boxes coloured by unit — to judge a detection in
              its context (artifact, overlap, noise).
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from nims.analysis.spike.correlogram import correlogram, isi_histogram

from .. import plot_theme
from .spike_curation_views import unit_color

CONTEXT_S = 0.025       # ± seconds of trace around a spike


def _bars(plot, x, h, width, color):
    plot.addItem(pg.BarGraphItem(x=x, height=h, width=width, brush=pg.mkBrush(color), pen=pg.mkPen(None)))


class Correlograms(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.isi = pg.PlotWidget(title="ISI")
        self.acg = pg.PlotWidget(title="Autocorrelogram")
        self.ccg = pg.PlotWidget(title="Cross-correlogram")
        for p in (self.isi, self.acg, self.ccg):
            p.setMenuEnabled(False)
            p.setLabel("bottom", "ms")
            p.setMinimumHeight(90)
        self.info = QLabel("Pick a unit (two units: cross-correlogram).")
        self.info.setStyleSheet("color:#607d8b;")
        self.info.setWordWrap(True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.addWidget(self.info)
        lay.addWidget(self.isi)
        lay.addWidget(self.acg)
        lay.addWidget(self.ccg)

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
            return unit_color(k, max(int(lab.max()) + 1, 1) if len(lab) else 1, 200)

        t1 = times(units[0])
        edges, counts = isi_histogram(t1, bin_ms=0.5, max_ms=50)
        for p in (self.isi, self.acg):
            p.addItem(pg.LinearRegionItem((-refractory_ms, refractory_ms) if p is self.acg else (0, refractory_ms),
                                          movable=False, brush=pg.mkBrush(229, 57, 53, 40), pen=pg.mkPen(None)))
        _bars(self.isi, edges + 0.25, counts, 0.5, colour(units[0]))
        centres, acg = correlogram(t1, bin_ms=1.0, window_ms=50)
        _bars(self.acg, centres, acg, 1.0, colour(units[0]))
        viol = int((np.diff(t1) < refractory_ms / 1000).sum()) if len(t1) > 1 else 0
        text = f"Ch {units[0][0]} unit {units[0][1]}: {len(t1)} spikes, {viol} ISI < {refractory_ms:g} ms"
        if len(units) >= 2:
            t2 = times(units[1])
            centres, ccg = correlogram(t1, t2, bin_ms=1.0, window_ms=50)
            _bars(self.ccg, centres, ccg, 1.0, plot_theme.DARK)
            self.ccg.setTitle(f"Cross-correlogram: unit {units[0][1]} × ch {units[1][0]} unit {units[1][1]}")
        self.info.setText(text)


class RawTrace(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.plot = pg.PlotWidget()
        self.plot.setLabel("bottom", "Time", units="s")
        self.plot.setLabel("left", "µV")
        self.info = QLabel("Connect the recording to the block's 'signal' input to see spikes in the raw trace.")
        self.info.setWordWrap(True)
        self.info.setStyleSheet("color:#607d8b;")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.addWidget(self.info)
        lay.addWidget(self.plot, 1)

    def show_spike(self, x, c, spike: int | None):
        self.plot.plotItem.clear()
        if x is None:
            self.info.setText("Connect the recording to the block's 'signal' input to see spikes in the raw trace.")
            return
        if c is None or spike is None or spike >= c.n_spikes:
            self.info.setText("Pick a spike to see it in the recording.")
            return
        ch = c.spike_channel[spike]
        if ch not in x.channels:
            self.info.setText(f"Channel {ch} is not in the connected recording.")
            return
        row = x.row_of(ch)
        centre = int(c.peak_index[spike])
        half = int(CONTEXT_S * x.fs)
        a, b = max(0, centre - half), min(x.n_samples, centre + half)
        t0 = float(getattr(x, "t0", 0.0))
        t = t0 + np.arange(a, b) / x.fs
        self.plot.plot(t, x.data[row, a:b], pen=pg.mkPen((96, 125, 139)))
        m = np.flatnonzero((c.spike_channel == ch) & (c.peak_index >= a) & (c.peak_index < b))
        lab = c.labels[c.spike_channel == ch]
        n_colors = max(int(lab.max()) + 1, 1) if len(lab) else 1
        for i in m:
            s0 = int(c.peak_index[i]) - c.pre
            seg = slice(max(a, s0), min(b, s0 + c.pre + c.post))
            pen = pg.mkPen(plot_theme.DARK, width=2.2) if i == spike else \
                pg.mkPen(unit_color(int(c.labels[i]), n_colors), width=1.5)
            self.plot.plot(t0 + np.arange(seg.start, seg.stop) / x.fs, x.data[row, seg], pen=pen)
        self.info.setText(f"Spike at {t0 + centre / x.fs:.4f} s on channel {ch} (unit {int(c.labels[spike])}); "
                          f"{len(m) - 1} other spike(s) within ±{CONTEXT_S * 1000:g} ms")
