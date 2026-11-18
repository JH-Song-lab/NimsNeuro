"""Window of the Burst detection block (double-click the block): its settings on the left (method, limits, units),
on the right the unit picked in the Unit box over the recording — its spikes as ticks, those in bursts coloured,
with the bursts shaded —
and below, each spike's interval to the next spike (log scale) with the spikes inside bursts coloured, so the
limits can be set by eye (the bursts sit below a gap in the intervals). The two plots pan and zoom together in
time. The line above gives the unit's bursts per minute, mean length and share of spikes in bursts. The block
attaches what is drawn to its table (BurstView, nims/modules/processor/spike/burst_detection.py).
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import QComboBox, QSplitter, QVBoxLayout, QWidget
from PySide6.QtCore import Qt

from nims.modules.processor.spike.burst_detection import BLOCK_NAME, BurstView

from nims.framework.gui import plot_theme
from nims.framework.gui.windows.registry import register_window
from nims.framework.gui.windows.settings_plot_window import SettingsPlotWindow, controls_row, keep_choice

SPIKE = plot_theme.DARK
BURST = plot_theme.CATEGORICAL[1]


@register_window(BLOCK_NAME)
class BurstDetectionWindow(SettingsPlotWindow):
    def build_plot(self, panel: QWidget):
        self.unit_combo = QComboBox()
        self.unit_combo.setMinimumContentsLength(8)
        self.unit_combo.currentIndexChanged.connect(lambda *_: self.redraw())
        self.info.setWordWrap(True)
        self.raster = pg.PlotWidget(title="Spikes and bursts")
        self.raster.setLabel("bottom", "Time (s)")   # plain seconds: recordings often start at 3000 s (no "ks")
        self.raster.hideAxis("left")
        self.raster.setMouseEnabled(y=False)
        self.isi = pg.PlotWidget(title="Interval to the next spike")
        self.isi.setLabel("bottom", "Time (s)")   # plain seconds: recordings often start at 3000 s (no "ks")
        self.isi.setLabel("left", "Interval (s)")
        self.isi.setLogMode(y=True)
        self.isi.setXLink(self.raster)
        split = QSplitter(Qt.Vertical)
        split.addWidget(self.raster)
        split.addWidget(self.isi)
        split.setSizes([260, 320])
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(4, 0, 4, 4)
        lay.addLayout(controls_row("Unit", self.unit_combo))
        lay.addWidget(self.info)
        lay.addWidget(split, 1)

    def draw(self, view):
        if not hasattr(self, "raster"):
            return
        self.raster.plotItem.clear()
        self.isi.plotItem.clear()
        if not isinstance(view, BurstView) or not view.units:
            self.info.setText("waiting for the result…")
            return
        keep_choice(self.unit_combo, [f"{u} ({lab})" if lab else u for u, lab in zip(view.units, view.labels)])
        i = self.unit_combo.currentIndex()
        if not 0 <= i < len(view.units):
            return
        t, inside = np.asarray(view.times[i], float), np.asarray(view.in_burst[i], bool)
        c = pg.mkColor(BURST)
        c.setAlpha(70)
        for a, b in view.bursts[i]:
            region = pg.LinearRegionItem(values=(a, max(b, a + 1e-4)), movable=False, brush=pg.mkBrush(c),
                                         pen=pg.mkPen(None))
            region.setZValue(-10)
            self.raster.addItem(region)
        # spikes as ticks; those in bursts in the burst colour (a burst is often thinner than a pixel at full view)
        for sel, color, name in ((~inside, SPIKE, "spikes"), (inside, BURST, "spikes in bursts")):
            if sel.any():
                ts = t[sel]
                self.raster.plot(np.repeat(ts, 3), np.tile([0.0, 1.0, np.nan], len(ts)),
                                 pen=pg.mkPen(color, width=1.5 if color == BURST else 1), connect="finite", name=name)
        self.raster.setYRange(-0.2, 1.2, padding=0)
        if len(t) > 1:
            isi = np.diff(t)
            first = inside[:-1] & inside[1:]          # both ends of the interval are in one burst
            out = ~first
            self.isi.plot(t[:-1][out], isi[out], pen=None, symbol="o", symbolSize=4, symbolPen=None,
                          symbolBrush=pg.mkBrush(120, 120, 120, 160), name="outside bursts")
            if first.any():
                self.isi.plot(t[:-1][first], isi[first], pen=None, symbol="o", symbolSize=5, symbolPen=None,
                              symbolBrush=pg.mkBrush(BURST), name="in bursts")
        self.raster.setXRange(*view.span, padding=0.01)
        self.info.setText(view.texts[i] if i < len(view.texts) else "")
