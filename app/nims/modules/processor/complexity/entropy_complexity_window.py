"""Window of the Entropy & complexity block (double-click the block): its settings on the left; on the right the
measure picked in the Measure box — one bar per channel for the whole recording, or one line per channel over time
when the block uses windows (a channel picked in the Channel box is drawn thick). Choices only change the drawing
and are kept while the results change; the block attaches the values to its table (EntropyView,
nims/modules/processor/complexity/entropy_complexity.py).
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import QComboBox, QVBoxLayout, QWidget

from nims.api.gui import (SettingsPlotWindow, channel_color, controls_row, keep_choice, link_time_axis, plot_theme,
                          register_window)
from nims.modules.processor.complexity.entropy_complexity import BLOCK_NAME, COLUMNS, EntropyView

ALL = "All channels"


@register_window(BLOCK_NAME)
class EntropyComplexityWindow(SettingsPlotWindow):
    def build_plot(self, panel: QWidget):
        self.measure_combo = QComboBox()
        self.measure_combo.setMinimumContentsLength(14)
        self.measure_combo.currentIndexChanged.connect(lambda *_: self.redraw())
        self.channel_combo = QComboBox()
        self.channel_combo.currentIndexChanged.connect(lambda *_: self.redraw())
        self.info.setWordWrap(True)
        self.plot = pg.PlotWidget()
        self.plot.showGrid(x=False, y=True, alpha=0.2)
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(4, 0, 4, 4)
        lay.addLayout(controls_row("Measure", self.measure_combo, "Channel", self.channel_combo))
        lay.addWidget(self.info)
        lay.addWidget(self.plot, 1)

    def draw(self, view):
        if not hasattr(self, "plot"):
            return
        item = self.plot.plotItem
        item.clear()
        if not isinstance(view, EntropyView) or not view.measures:
            self.info.setText("waiting for the result…")
            return
        keep_choice(self.measure_combo, [COLUMNS.get(k, k) for k in view.measures])
        keep_choice(self.channel_combo, [ALL] + [str(c) for c in view.channels])
        m = self.measure_combo.currentIndex()
        if not 0 <= m < len(view.measures):
            return
        key = view.measures[m]
        values = view.values[key]
        n = len(view.channels)
        self.plot.setLabel("left", COLUMNS.get(key, key))
        picked = self.channel_combo.currentIndex() - 1
        if view.windowed:
            self.plot.setLabel("bottom", "Window start", units="s")
            link_time_axis(self.plot)   # Link time (window header)
            self.plot.getAxis("bottom").setTicks(None)
            for i in range(n):
                width = 3 if i == picked else 1.2
                alpha = 255 if picked < 0 or i == picked else 90
                item.plot(view.starts, values[i], pen=pg.mkPen(channel_color(i, n, alpha), width=width),
                          name=str(view.channels[i]))
        else:
            self.plot.setLabel("bottom", "Channel")
            link_time_axis(self.plot, None)
            v = values[:, 0]
            brushes = [pg.mkBrush(channel_color(i, n, 255 if picked < 0 or i == picked else 90)) for i in range(n)]
            item.addItem(pg.BarGraphItem(x=np.arange(n), height=np.nan_to_num(v), width=0.7, brushes=brushes,
                                         pen=pg.mkPen(plot_theme.DARK, width=0.5)))
            self.plot.getAxis("bottom").setTicks([[(i, str(c)) for i, c in enumerate(view.channels)]])
        finite = values[np.isfinite(values)]
        rng = f" · range {finite.min():.4g} – {finite.max():.4g}" if finite.size else ""
        self.info.setText(f"{COLUMNS.get(key, key)} · {n} channel(s)"
                          + (f" · {len(view.starts)} windows" if view.windowed else " · whole recording") + rng)
