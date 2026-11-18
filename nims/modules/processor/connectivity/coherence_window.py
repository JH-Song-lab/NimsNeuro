"""Window of the Coherence block (double-click the block): its settings on the left (channels, pairs, window,
bands …), on the right the coherence spectrum of one channel pair.

The Pair box picks the pair ("A–B"); Show switches between the magnitude-squared coherence (0 … 1), the
phase of the cross-spectrum (radians; negative when B lags A) and the imaginary coherence (−1 … 1).
"Mean of all pairs" adds the average over every pair as a dashed grey line, "Bands" shades the ticked
frequency bands, and the frequency range boxes zoom the frequency axis. These only change the drawing and
are kept while the results change; every block setting recomputes the block and the curve follows at once.
The curves come attached to the block's table (CoherenceView, nims/modules/processor/connectivity/coherence.py).
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QVBoxLayout, QWidget

from nims.modules.processor.connectivity.coherence import BLOCK_NAME, CoherenceView

from nims.framework.gui.plot_theme import channel_color
from nims.framework.gui.windows.registry import register_window
from nims.framework.gui.windows.settings_plot_window import SettingsPlotWindow, controls_row, keep_choice

SHOW = {"Coherence": ("coherence", "Coherence", (0.0, 1.0)),
        "Phase": ("phase", "Phase (rad)", (-np.pi, np.pi)),
        "Imaginary coherence": ("imag", "Imaginary coherence", (-1.0, 1.0))}
DEFAULT_FMAX = 200.0


@register_window(BLOCK_NAME)
class CoherenceWindow(SettingsPlotWindow):
    def build_plot(self, panel: QWidget):
        self.plot = pg.PlotWidget()
        self.plot.setLabel("bottom", "Frequency", units="Hz")
        self.plot.showGrid(x=True, y=True, alpha=0.2)
        self.pair_combo = QComboBox()
        self.pair_combo.setMinimumContentsLength(8)
        self.pair_combo.currentIndexChanged.connect(lambda *_: self.redraw())
        self.show_combo = QComboBox()
        self.show_combo.addItems(list(SHOW))
        self.show_combo.currentIndexChanged.connect(lambda *_: self.redraw())
        self.mean_box = QCheckBox("Mean of all pairs")
        self.mean_box.toggled.connect(lambda *_: self.redraw())
        self.bands_box = QCheckBox("Bands")
        self.bands_box.setToolTip("Shade the frequency bands ticked in the settings")
        self.bands_box.toggled.connect(lambda *_: self.redraw())
        self.f_lo, self.f_hi = QDoubleSpinBox(), QDoubleSpinBox()
        for w, v in ((self.f_lo, 0.0), (self.f_hi, DEFAULT_FMAX)):
            w.setRange(0, 1e6)
            w.setDecimals(1)
            w.setSuffix(" Hz")
            w.setValue(v)
            w.setKeyboardTracking(False)
            w.valueChanged.connect(self._range)
        self._fmax = None
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(4, 0, 4, 4)
        lay.addLayout(controls_row("Pair", self.pair_combo, "Show", self.show_combo, self.mean_box, self.bands_box))
        lay.addLayout(controls_row("Frequency range", self.f_lo, "–", self.f_hi))
        lay.addWidget(self.info)
        lay.addWidget(self.plot, 1)

    def _range(self):
        lo, hi = self.f_lo.value(), self.f_hi.value()
        if hi > lo:
            self.plot.setXRange(lo, hi, padding=0)

    def draw(self, view):
        if not hasattr(self, "plot"):
            return
        self.plot.plotItem.clear()
        if not isinstance(view, CoherenceView) or not view.pairs:
            self.info.setText("waiting for the result…")   # the pair list stays for the next result
            return
        keep_choice(self.pair_combo, list(view.pairs))
        fmax = float(view.freqs[-1]) if len(view.freqs) else 1.0
        if fmax != self._fmax:   # a new frequency axis: the range boxes stop at its end
            first = self._fmax is None
            self._fmax = fmax
            for w in (self.f_lo, self.f_hi):
                w.blockSignals(True)
                w.setMaximum(fmax)
                w.blockSignals(False)
            if first:
                self.f_hi.blockSignals(True)
                self.f_hi.setValue(min(DEFAULT_FMAX, fmax))
                self.f_hi.blockSignals(False)
        attr, label, yr = SHOW[self.show_combo.currentText()]
        values = np.asarray(getattr(view, attr), float)
        self.plot.setLabel("left", label)
        if self.bands_box.isChecked():
            for k, (name, lo, hi) in enumerate(view.bands):
                if hi > lo:
                    c = channel_color(k, max(len(view.bands), 1), 40)
                    region = pg.LinearRegionItem(values=(lo, hi), movable=False, brush=pg.mkBrush(c),
                                                 pen=pg.mkPen(None))
                    region.setZValue(-10)
                    self.plot.addItem(region)
        row = self.pair_combo.currentIndex()
        if self.mean_box.isChecked() and len(values) > 1:
            mean = np.angle(np.exp(1j * values).mean(axis=0)) if attr == "phase" else values.mean(axis=0)
            self.plot.plot(view.freqs, mean, pen=pg.mkPen((140, 140, 140), width=1.5, style=Qt.DashLine),
                           name="mean of all pairs")
        if 0 <= row < len(values):
            self.plot.plot(view.freqs, values[row], pen=pg.mkPen(channel_color(row, len(view.pairs)), width=2),
                           name=view.pairs[row])
            self.plot.setTitle(f"{label} — pair {view.pairs[row]}")
        self.plot.setYRange(*yr, padding=0.05)
        self._range()
        df = view.freqs[1] - view.freqs[0] if len(view.freqs) > 1 else 0
        self.info.setText(f"{len(view.pairs)} pairs · {view.n_windows} windows averaged · resolution {df:g} Hz")
