"""Window of the Phase locking (PLV) block (double-click the block): its settings on the left; on the right, for the
band picked in the Band box, the PLV / PLI / wPLI (Show box) of every two channels as a matrix (0 … 1, grey = pair
not compared; click a cell to pick that pair), and the distribution of the phase difference of the pair picked in
the Pair box (share of samples per 10°; one peak = locked at that lag, flat = not locked). The line above gives
the pair's values. Choices only change the drawing and are kept while the results change; the block attaches what
is drawn to its table (PlvView, nims/modules/processor/connectivity/plv.py).
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QSplitter, QVBoxLayout, QWidget

from nims.modules.processor.connectivity.plv import BLOCK_NAME, PlvView

from nims.framework.gui import plot_theme
from nims.framework.gui.windows.registry import register_window
from nims.framework.gui.windows.settings_plot_window import SettingsPlotWindow, controls_row, keep_choice

SHOW = {"PLV": "plv", "PLI": "pli", "wPLI": "wpli"}
MAX_TICKS = 40
BAR = plot_theme.CATEGORICAL[0]


@register_window(BLOCK_NAME)
class PlvWindow(SettingsPlotWindow):
    size = (1300, 760)

    def build_plot(self, panel: QWidget):
        self.band_combo = QComboBox()
        self.band_combo.setMinimumContentsLength(16)
        self.band_combo.currentIndexChanged.connect(lambda *_: self.redraw())
        self.show_combo = QComboBox()
        self.show_combo.addItems(list(SHOW))
        self.show_combo.currentIndexChanged.connect(lambda *_: self.redraw())
        self.pair_combo = QComboBox()
        self.pair_combo.setMinimumContentsLength(8)
        self.pair_combo.currentIndexChanged.connect(lambda *_: self.redraw())
        self.info.setWordWrap(True)
        self.matrix = pg.PlotWidget()
        self.matrix.setAspectLocked(True)
        self.matrix.invertY(True)
        self.matrix.setMenuEnabled(False)
        cmap = pg.colormap.get("viridis")
        self.image = pg.ImageItem()
        self.image.setColorMap(cmap)
        self.image.mouseClickEvent = self._clicked
        self.matrix.addItem(self.image)
        self.bar = pg.ColorBarItem(values=(0, 1), colorMap=cmap, interactive=False)
        self.bar.setImageItem(self.image, insert_in=self.matrix.plotItem)
        self.phase = pg.PlotWidget(title="Phase difference")
        self.phase.setLabel("bottom", "Phase A − B (degrees)")
        self.phase.setLabel("left", "Samples (%)")
        self.phase.showGrid(x=True, y=True, alpha=0.2)
        split = QSplitter(Qt.Horizontal)
        split.addWidget(self.matrix)
        split.addWidget(self.phase)
        split.setSizes([440, 500])
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(4, 0, 4, 4)
        lay.addLayout(controls_row("Band", self.band_combo, "Show", self.show_combo, "Pair", self.pair_combo))
        lay.addWidget(self.info)
        lay.addWidget(split, 1)

    def _clicked(self, ev):
        view = self.view
        if not isinstance(view, PlvView):
            return
        j, i = int(ev.pos().x()), int(ev.pos().y())
        for k, (a, b) in enumerate(view.pairs):
            if {a, b} == {i, j}:
                self.pair_combo.setCurrentIndex(k)
                ev.accept()
                return

    def draw(self, view):
        if not hasattr(self, "phase"):
            return
        self.phase.plotItem.clear()
        for it in [it for it in self.matrix.plotItem.items if getattr(it, "nims_grey", False)]:
            self.matrix.removeItem(it)
        if not isinstance(view, PlvView) or not view.pairs:
            self.image.clear()
            self.info.setText("waiting for the result…")
            return
        keep_choice(self.band_combo, [f"{n} ({lo:g}–{hi:g} Hz)" for n, lo, hi in view.bands])
        keep_choice(self.pair_combo, list(view.labels))
        b = max(self.band_combo.currentIndex(), 0)
        key = SHOW[self.show_combo.currentText()]
        values = getattr(view, key)[:, b]
        n = len(view.channels)
        mat = np.full((n, n), np.nan)
        for (i, j), v in zip(view.pairs, values):
            mat[i, j] = mat[j, i] = v
        self.image.setImage(np.nan_to_num(mat, nan=0.0).T, levels=(0.0, 1.0), autoLevels=False)
        if np.isnan(mat).any():
            ys, xs = np.nonzero(np.isnan(mat))
            cells = pg.ScatterPlotItem(xs + 0.5, ys + 0.5, symbol="s", size=1.0, pxMode=False, pen=None,
                                       brush=pg.mkBrush(200, 200, 200))
            cells.nims_grey = True
            self.matrix.addItem(cells)
        ticks = [(k + 0.5, str(c)) for k, c in enumerate(view.channels)] if n <= MAX_TICKS else []
        for side in ("bottom", "left"):
            self.matrix.getAxis(side).setTicks([ticks])
        self.matrix.setTitle(f"{self.show_combo.currentText()} — {view.bands[b][0]}")
        k = self.pair_combo.currentIndex()
        if not 0 <= k < len(view.pairs):
            return
        deg = np.degrees(view.edges)
        h = 100.0 * view.hist[k, b]
        self.phase.addItem(pg.BarGraphItem(x0=deg[:-1], x1=deg[1:], y0=0, y1=h, brush=pg.mkBrush(BAR), pen=None))
        self.phase.addLine(x=0, pen=pg.mkPen(plot_theme.DARK, style=Qt.DashLine))
        self.phase.setXRange(-180, 180, padding=0.02)
        self.phase.setTitle(f"Phase difference — {view.labels[k]}")
        self.info.setText(f"{view.labels[k]} · {view.bands[b][0]}: PLV {view.plv[k, b]:.3f} · PLI "
                          f"{view.pli[k, b]:.3f} · wPLI {view.wpli[k, b]:.3f} · {len(view.pairs)} pairs")
