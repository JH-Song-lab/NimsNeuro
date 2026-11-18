"""Window of the Cross-correlation block (double-click the block): its settings on the left (channels, pairs,
max lag, downsampling, peak …), on the right r against the lag (ms) of one channel pair.

The Pair box picks the pair ("A–B"). A positive lag means B follows A. The red dot marks the peak chosen
in the settings (largest |r|, largest r or most negative r) and the line above the plot gives its value
and lag; dashed lines mark lag 0 and r = 0. The pair choice only changes the drawing and is kept while the
results change; every block setting recomputes the block and the curve follows at once.
The curves come attached to the block's table (CrossCorrelationView,
nims/modules/processor/connectivity/cross_correlation.py).
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QVBoxLayout, QWidget

from nims.modules.processor.connectivity.cross_correlation import BLOCK_NAME, CrossCorrelationView

from nims.framework.gui.plot_theme import channel_color
from nims.framework.gui.windows.registry import register_window
from nims.framework.gui.windows.settings_plot_window import SettingsPlotWindow, controls_row, keep_choice

PEAK_TEXT = {"abs": "largest |r|", "max": "largest r", "min": "most negative r"}


@register_window(BLOCK_NAME)
class CrossCorrelationWindow(SettingsPlotWindow):
    def build_plot(self, panel: QWidget):
        self.plot = pg.PlotWidget()
        self.plot.setLabel("left", "r")
        self.plot.setLabel("bottom", "Lag (B after A)", units="ms")
        self.plot.showGrid(x=True, y=True, alpha=0.2)
        self.pair_combo = QComboBox()
        self.pair_combo.setMinimumContentsLength(8)
        self.pair_combo.currentIndexChanged.connect(lambda *_: self.redraw())
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(4, 0, 4, 4)
        lay.addLayout(controls_row("Pair", self.pair_combo))
        lay.addWidget(self.info)
        lay.addWidget(self.plot, 1)

    def draw(self, view):
        if not hasattr(self, "plot"):
            return
        self.plot.plotItem.clear()
        dash = pg.mkPen((140, 140, 140), style=Qt.DashLine)
        self.plot.addLine(x=0, pen=dash)
        self.plot.addLine(y=0, pen=dash)
        if not isinstance(view, CrossCorrelationView) or not view.pairs:
            self.info.setText("waiting for the result…")   # the pair list stays for the next result
            return
        keep_choice(self.pair_combo, list(view.pairs))
        row = self.pair_combo.currentIndex()
        if not 0 <= row < len(view.r):
            return
        lags_ms = 1000.0 * np.asarray(view.lags, float)
        self.plot.plot(lags_ms, view.r[row], pen=pg.mkPen(channel_color(row, len(view.pairs)), width=2),
                       name=view.pairs[row])
        r, lag = view.peak(row)
        if np.isfinite(r):
            self.plot.plot([1000.0 * lag], [r], pen=None, symbol="o", symbolSize=9,
                           symbolBrush=pg.mkBrush(220, 60, 60), name="peak")
            self.info.setText(f"peak ({PEAK_TEXT.get(view.peak_mode, view.peak_mode)}): r = {r:.3f} at "
                              f"{1000.0 * lag:+.3g} ms · lag step {1000.0 / view.fs:g} ms")
        self.plot.setTitle(f"Cross-correlation — pair {view.pairs[row]}")
        self.plot.setYRange(-1.0, 1.0, padding=0.05)
