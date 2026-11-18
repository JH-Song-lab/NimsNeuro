"""Window of the Granger causality block (double-click the block): its settings on the left; on the right the
spectral Granger causality of the pair picked in the Pair box in both directions (A → B and B → A), optionally the
ticked bands shaded, the frequency range zoomable. The line above gives the time-domain GC, p-values and model
order. Choices only change the drawing and are kept while the results change; the block attaches the curves to its
table (GrangerView, nims/modules/processor/connectivity/granger.py).
"""
from __future__ import annotations

import pyqtgraph as pg
from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QVBoxLayout, QWidget

from nims.modules.processor.connectivity.granger import BLOCK_NAME, GrangerView

from nims.framework.gui import plot_theme
from nims.framework.gui.plot_theme import channel_color
from nims.framework.gui.windows.registry import register_window
from nims.framework.gui.windows.settings_plot_window import SettingsPlotWindow, controls_row, keep_choice

AB, BA = plot_theme.CATEGORICAL[0], plot_theme.CATEGORICAL[1]


def _p(v: float) -> str:
    return "p < 0.001" if v < 0.001 else f"p = {v:.3f}"


@register_window(BLOCK_NAME)
class GrangerWindow(SettingsPlotWindow):
    def build_plot(self, panel: QWidget):
        self.pair_combo = QComboBox()
        self.pair_combo.setMinimumContentsLength(8)
        self.pair_combo.currentIndexChanged.connect(lambda *_: self.redraw())
        self.bands_box = QCheckBox("Bands")
        self.bands_box.setToolTip("Shade the frequency bands ticked in the settings")
        self.bands_box.toggled.connect(lambda *_: self.redraw())
        self.f_hi = QDoubleSpinBox()
        self.f_hi.setRange(1, 1e6)
        self.f_hi.setDecimals(1)
        self.f_hi.setSuffix(" Hz")
        self.f_hi.setValue(100.0)
        self.f_hi.setKeyboardTracking(False)
        self.f_hi.valueChanged.connect(lambda *_: self.redraw())
        self.info.setWordWrap(True)
        self.plot = pg.PlotWidget()
        self.plot.setLabel("bottom", "Frequency", units="Hz")
        self.plot.setLabel("left", "Granger causality")
        self.plot.showGrid(x=True, y=True, alpha=0.2)
        self.plot.addLegend(offset=(-10, 10))
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(4, 0, 4, 4)
        lay.addLayout(controls_row("Pair", self.pair_combo, self.bands_box, "Up to", self.f_hi))
        lay.addWidget(self.info)
        lay.addWidget(self.plot, 1)

    def draw(self, view):
        if not hasattr(self, "plot"):
            return
        item = self.plot.plotItem
        item.clear()
        if not isinstance(view, GrangerView) or not view.labels:
            self.info.setText("waiting for the result…")
            return
        keep_choice(self.pair_combo, list(view.labels))
        k = self.pair_combo.currentIndex()
        if not 0 <= k < len(view.labels):
            return
        a, b = view.ends[k]
        if self.bands_box.isChecked():
            for i, (_, lo, hi) in enumerate(view.bands):
                if hi > lo:
                    region = pg.LinearRegionItem(values=(lo, hi), movable=False,
                                                 brush=pg.mkBrush(channel_color(i, max(len(view.bands), 1), 40)),
                                                 pen=pg.mkPen(None))
                    region.setZValue(-10)
                    item.addItem(region)
        item.plot(view.freqs, view.ab[k], pen=pg.mkPen(AB, width=2.5), name=f"{a} → {b}")
        item.plot(view.freqs, view.ba[k], pen=pg.mkPen(BA, width=2.5), name=f"{b} → {a}")
        self.plot.setXRange(0, min(self.f_hi.value(), float(view.freqs[-1])), padding=0)
        g_ab, p_ab, g_ba, p_ba, order = view.time[k]
        self.plot.setTitle(f"Spectral Granger causality — pair {view.labels[k]}")
        self.info.setText(f"{a} → {b}: GC {g_ab:.4f} ({_p(p_ab)}) · {b} → {a}: GC {g_ba:.4f} ({_p(p_ba)}) · "
                          f"model order {order}")
