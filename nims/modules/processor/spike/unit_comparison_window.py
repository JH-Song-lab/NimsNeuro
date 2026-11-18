"""Window of the Unit comparison block (double-click the block): its settings on the left; on the right the
correlation between the templates of every two units as a matrix (red = alike, blue = opposite, grey = not compared;
click a cell to pick that pair) and the two templates of the pair picked in the Pair box (most similar first) on top
of each other, the second shifted by the best-matching lag. The line above gives the pair's values. Choices only
change the drawing and are kept while the results change; the block attaches what is drawn to its table
(UnitComparisonView, nims/modules/processor/spike/unit_comparison.py).
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QSplitter, QVBoxLayout, QWidget

from nims.modules.processor.spike.unit_comparison import BLOCK_NAME, UnitComparisonView

from nims.framework.gui import plot_theme
from nims.framework.gui.windows.registry import register_window
from nims.framework.gui.windows.settings_plot_window import SettingsPlotWindow, controls_row, keep_choice

A_COLOR, B_COLOR = plot_theme.CATEGORICAL[0], plot_theme.CATEGORICAL[1]
MAX_TICKS = 40


def _pair_text(view: UnitComparisonView, i: int, j: int, r: float) -> str:
    return f"{view.units[i]}  ×  {view.units[j]}   (r = {r:.3f})" if np.isfinite(r) else \
        f"{view.units[i]}  ×  {view.units[j]}"


def correlation_lut() -> np.ndarray:
    """Blue (−1) → white (0) → red (1)."""
    return pg.ColorMap([0.0, 0.5, 1.0], [(33, 102, 172), (247, 247, 247), (178, 24, 43)]).getLookupTable(nPts=256)


@register_window(BLOCK_NAME)
class UnitComparisonWindow(SettingsPlotWindow):
    size = (1300, 760)

    def build_plot(self, panel: QWidget):
        self.pair_combo = QComboBox()
        self.pair_combo.setMinimumContentsLength(24)
        self.pair_combo.currentIndexChanged.connect(lambda *_: self.redraw())
        self.info.setWordWrap(True)
        self.matrix = pg.PlotWidget(title="Template correlation")
        self.matrix.setAspectLocked(True)
        self.matrix.invertY(True)
        self.matrix.setMenuEnabled(False)
        self.image = pg.ImageItem()
        self.image.setLookupTable(correlation_lut())
        self.image.setLevels((-1.0, 1.0))
        self.image.mouseClickEvent = self._clicked
        self.matrix.addItem(self.image)
        self.bar = pg.ColorBarItem(values=(-1, 1), colorMap=pg.ColorMap([0.0, 0.5, 1.0], [(33, 102, 172),
                                   (247, 247, 247), (178, 24, 43)]), interactive=False, label="r")
        self.bar.setImageItem(self.image, insert_in=self.matrix.plotItem)
        self.overlay = pg.PlotWidget(title="Templates")
        self.overlay.setLabel("bottom", "Time from detection (ms)")
        self.overlay.setLabel("left", "Amplitude (µV)")
        self.overlay.showGrid(x=True, y=True, alpha=0.2)
        self.overlay.addLegend(offset=(-10, 10))
        split = QSplitter(Qt.Horizontal)
        split.addWidget(self.matrix)
        split.addWidget(self.overlay)
        split.setSizes([420, 520])
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(4, 0, 4, 4)
        lay.addLayout(controls_row("Pair", self.pair_combo))
        lay.addWidget(self.info)
        lay.addWidget(split, 1)

    def _clicked(self, ev):
        """A click on a cell picks that pair (when it was compared)."""
        view = self.view
        if not isinstance(view, UnitComparisonView):
            return
        pos = ev.pos()
        j, i = int(pos.x()), int(pos.y())
        for k, (a, b, _, _) in enumerate(view.pairs):
            if {a, b} == {i, j}:
                self.pair_combo.setCurrentIndex(k)
                ev.accept()
                return

    def draw(self, view):
        if not hasattr(self, "overlay"):
            return
        self.overlay.plotItem.clear()
        if not isinstance(view, UnitComparisonView) or not view.pairs:
            self.image.clear()
            self.info.setText("waiting for the result…")
            return
        n = len(view.units)
        shown = np.where(np.isfinite(view.corr), view.corr, np.nan)
        img = np.nan_to_num(shown, nan=0.0)
        self.image.setImage(img.T, levels=(-1.0, 1.0), autoLevels=False)   # x = column (unit b), y = row (unit a)
        grey = np.isnan(shown)
        for it in [it for it in self.matrix.plotItem.items if getattr(it, "nims_grey", False)]:
            self.matrix.removeItem(it)
        if grey.any():
            ys, xs = np.nonzero(grey)
            cells = pg.ScatterPlotItem(xs + 0.5, ys + 0.5, symbol="s", size=1.0, pxMode=False, pen=None,
                                       brush=pg.mkBrush(200, 200, 200))
            cells.nims_grey = True
            self.matrix.addItem(cells)
        # names down the side, numbers along the bottom (names side by side would run into each other)
        left = [(k + 0.5, f"{k + 1}  {u}") for k, u in enumerate(view.units)] if n <= MAX_TICKS else []
        bottom = [(k + 0.5, str(k + 1)) for k in range(n)] if n <= MAX_TICKS else []
        self.matrix.getAxis("left").setTicks([left])
        self.matrix.getAxis("bottom").setTicks([bottom])
        keep_choice(self.pair_combo, [_pair_text(view, i, j, r) for i, j, r, _ in view.pairs])
        k = self.pair_combo.currentIndex()
        if not 0 <= k < len(view.pairs):
            return
        i, j, r, lag = view.pairs[k]
        t = view.t_ms
        dt = (t[1] - t[0]) if len(t) > 1 else 0.0
        a, b = view.templates[i].astype(float), view.templates[j].astype(float)
        self.overlay.plot(t, a, pen=pg.mkPen(A_COLOR, width=2.5), name=view.units[i], connect="finite")
        self.overlay.plot(t - lag * dt, b, pen=pg.mkPen(B_COLOR, width=2.5, style=Qt.DashLine),
                          name=view.units[j] + (f" (shifted {-lag * dt:+.3f} ms)" if lag else ""), connect="finite")
        p2p = (np.nanmax(a) - np.nanmin(a)) / (np.nanmax(b) - np.nanmin(b)) if np.nanmax(b) > np.nanmin(b) else np.nan
        labels = [lab for lab in (view.labels[i], view.labels[j]) if lab]
        self.info.setText(f"{n} units · {len(view.pairs)} pairs compared · this pair: r = {r:.3f}, lag "
                          f"{lag * dt:+.3f} ms, peak-to-peak ratio {p2p:.2f}"
                          + (f" · labels {' / '.join(labels)}" if labels else ""))
