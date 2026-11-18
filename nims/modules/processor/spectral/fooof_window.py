"""Window of the FOOOF (specparam) block (double-click the block): its settings on the left; on the right the spectrum
of the channel picked in the Channel box (log10 power) with the aperiodic fit (dashed), the whole model (aperiodic +
peaks) and each peak marked at its centre frequency with its bandwidth shaded. "Log frequency" draws the frequency
axis in log10 (the fixed aperiodic fit is then a straight line). The line above gives r², the error and the
parameters. The block attaches the fits to its table (FooofView, nims/modules/processor/spectral/fooof.py).
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QComboBox, QVBoxLayout, QWidget

from nims.modules.processor.spectral.fooof import BLOCK_NAME, FooofView

from nims.framework.gui import plot_theme
from nims.framework.gui.windows.registry import register_window
from nims.framework.gui.windows.settings_plot_window import SettingsPlotWindow, controls_row, keep_choice

SPECTRUM = plot_theme.DARK
APERIODIC = plot_theme.CATEGORICAL[0]
MODEL = plot_theme.CATEGORICAL[1]


@register_window(BLOCK_NAME)
class FooofWindow(SettingsPlotWindow):
    def build_plot(self, panel: QWidget):
        self.channel_combo = QComboBox()
        self.channel_combo.setMinimumContentsLength(8)
        self.channel_combo.currentIndexChanged.connect(lambda *_: self.redraw())
        self.logx_box = QCheckBox("Log frequency")
        self.logx_box.toggled.connect(lambda *_: self.redraw())
        self.info.setWordWrap(True)
        self.plot = pg.PlotWidget()
        self.plot.setLabel("bottom", "Frequency", units="Hz")
        self.plot.setLabel("left", "log10 power")
        self.plot.showGrid(x=True, y=True, alpha=0.2)
        self.plot.addLegend(offset=(-10, 10))
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(4, 0, 4, 4)
        lay.addLayout(controls_row("Channel", self.channel_combo, self.logx_box))
        lay.addWidget(self.info)
        lay.addWidget(self.plot, 1)

    def draw(self, view):
        if not hasattr(self, "plot"):
            return
        item = self.plot.plotItem
        item.clear()
        if not isinstance(view, FooofView) or not view.fits:
            self.info.setText("waiting for the result…")
            return
        keep_choice(self.channel_combo, [f"{c} ({n})" if n else str(c) for c, n in zip(view.channels, view.names)])
        i = self.channel_combo.currentIndex()
        if not 0 <= i < len(view.fits):
            return
        fit = view.fits[i]
        logx = self.logx_box.isChecked()
        self.plot.setLogMode(x=logx, y=False)
        f = fit.freqs
        c = pg.mkColor(MODEL)
        c.setAlpha(45)
        for cf, pw, bw in fit.peaks:
            region = pg.LinearRegionItem(values=(cf - bw / 2, cf + bw / 2), movable=False, brush=pg.mkBrush(c),
                                         pen=pg.mkPen(None))
            if logx:
                region.setRegion((np.log10(max(cf - bw / 2, f[0])), np.log10(cf + bw / 2)))
            region.setZValue(-10)
            item.addItem(region)
        item.plot(f, fit.log_power, pen=pg.mkPen(SPECTRUM, width=1.5), name="spectrum")
        item.plot(f, fit.ap_fit, pen=pg.mkPen(APERIODIC, width=2, style=Qt.DashLine), name="aperiodic fit")
        item.plot(f, fit.model, pen=pg.mkPen(MODEL, width=2.5), name="model")
        if len(fit.peaks):
            at = [float(np.interp(cf, f, fit.model)) for cf in fit.peaks[:, 0]]
            item.plot(fit.peaks[:, 0], at, pen=None, symbol="t", symbolSize=11, symbolPen=None,
                      symbolBrush=pg.mkBrush(MODEL), name="peaks")
        item.setTitle(f"Channel {view.channels[i]}")
        self.info.setText(view.texts[i] if i < len(view.texts) else "")
