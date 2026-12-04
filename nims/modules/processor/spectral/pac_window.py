"""Window of the Phase-amplitude coupling block (double-click the block): its settings on the left; on the right, for
the pair picked in the Pair box, the phase-amplitude distribution (share of the fast amplitude per phase bin of the
slow rhythm, drawn over two cycles, with a dashed cosine showing where the slow wave's peak and trough are) and,
when the block computed it, the comodulogram (MI per phase frequency × amplitude frequency). The line above gives
the MI (and its z-score against the surrogates). The block attaches what is drawn to its table (PacView,
nims/modules/processor/spectral/pac.py).
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt
from PySide6.QtWidgets import QComboBox, QSplitter, QVBoxLayout, QWidget

from nims.api.gui import SettingsPlotWindow, controls_row, keep_choice, plot_theme, register_window
from nims.modules.processor.spectral.pac import BLOCK_NAME, PacView

BAR = plot_theme.CATEGORICAL[0]


@register_window(BLOCK_NAME)
class PacWindow(SettingsPlotWindow):
    size = (1300, 760)

    def build_plot(self, panel: QWidget):
        self.pair_combo = QComboBox()
        self.pair_combo.setMinimumContentsLength(10)
        self.pair_combo.currentIndexChanged.connect(lambda *_: self.redraw())
        self.info.setWordWrap(True)
        self.dist = pg.PlotWidget(title="Amplitude by phase")
        self.dist.setLabel("bottom", "Phase of the slow rhythm (degrees)")
        self.dist.setLabel("left", "Amplitude (% of all bins)")
        self.dist.showGrid(x=True, y=True, alpha=0.2)
        self.como = pg.PlotWidget(title="Comodulogram")
        self.como.setLabel("bottom", "Phase frequency", units="Hz")
        self.como.setLabel("left", "Amplitude frequency", units="Hz")
        cmap = pg.colormap.get("inferno")
        self.image = pg.ImageItem()
        self.image.setColorMap(cmap)
        self.como.addItem(self.image)
        self.bar = pg.ColorBarItem(colorMap=cmap, interactive=False, label="MI")
        self.bar.setImageItem(self.image, insert_in=self.como.plotItem)
        self.split = QSplitter(Qt.Horizontal)
        self.split.addWidget(self.dist)
        self.split.addWidget(self.como)
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(4, 0, 4, 4)
        lay.addLayout(controls_row("Pair", self.pair_combo))
        lay.addWidget(self.info)
        lay.addWidget(self.split, 1)

    def draw(self, view):
        if not hasattr(self, "dist"):
            return
        self.dist.plotItem.clear()
        if not isinstance(view, PacView) or not view.labels:
            self.image.clear()
            self.info.setText("waiting for the result…")
            return
        keep_choice(self.pair_combo, list(view.labels))
        k = self.pair_combo.currentIndex()
        if not 0 <= k < len(view.labels):
            return
        d = 100.0 * view.dists[k]
        nb = len(d)
        width = 360.0 / nb
        x0 = np.arange(2 * nb) * width - 180.0
        h = np.tile(d, 2)
        self.dist.addItem(pg.BarGraphItem(x0=x0, x1=x0 + width, y0=0, y1=h, brush=pg.mkBrush(BAR), pen=None))
        xs = np.linspace(-180, 540, 400)
        mid = 100.0 / nb                                     # a flat distribution
        half = (d.max() - d.min()) / 2 if d.max() > d.min() else 20.0 / nb
        self.dist.plot(xs, mid + half * np.cos(np.radians(xs)), pen=pg.mkPen(plot_theme.DARK, style=Qt.DashLine),
                       name="slow wave (cosine)")
        self.dist.addLine(y=mid, pen=pg.mkPen((150, 150, 150), style=Qt.DotLine))
        self.dist.setXRange(-180, 540, padding=0.01)
        has_como = view.como.size > 0
        self.como.setVisible(has_como)
        if has_como:
            img = view.como[k]
            pf, af = view.phase_freqs, view.amp_freqs
            dp = pf[1] - pf[0] if len(pf) > 1 else 1.0
            da = af[1] - af[0] if len(af) > 1 else 1.0
            finite = view.como[np.isfinite(view.como)]           # a pair with no samples left is NaN
            top = max(float(finite.max()), 1e-12) if finite.size else 1e-12
            self.image.setImage(img, autoLevels=False, levels=(0.0, top))
            self.image.setRect(QRectF(float(pf[0] - dp / 2), float(af[0] - da / 2), dp * len(pf), da * len(af)))
            self.bar.setLevels((0.0, top))
            self.como.setTitle(f"Comodulogram — {view.labels[k]}")
        z = view.z[k]
        self.dist.setTitle(f"Amplitude by phase — {view.labels[k]}")
        self.info.setText(f"{view.labels[k]}: MI {view.mis[k]:.3g}" + (f" · z {z:.2f}" if np.isfinite(z) else "")
                          + f" · {len(view.labels)} pair(s)")
