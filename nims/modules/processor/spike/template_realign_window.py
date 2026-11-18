"""Window of the Template realign block (double-click the block): its settings on the left; on the right, for the unit
picked in the Unit box, its waveforms as they came (left) and cut where they are now (right), the same spikes on the
same amplitude scale with their templates, and below how far each spike moved (histogram, ms; 0 = not moved).
A unit that was pinched at its peak and smeared elsewhere comes out as one tight band. The line above gives how
many spikes moved and the correlation with the template before → after. The block attaches what is drawn to its
table (RealignView, nims/modules/processor/spike/template_realign.py).
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QSplitter, QVBoxLayout, QWidget

from nims.modules.processor.spike.template_realign import BLOCK_NAME, RealignView

from nims.framework.gui import plot_theme
from nims.modlib.internal.plots.plot_helpers import snippets_path
from nims.framework.gui.windows.registry import register_window
from nims.framework.gui.windows.settings_plot_window import SettingsPlotWindow, controls_row, keep_choice

BEFORE, AFTER = plot_theme.CATEGORICAL[1], plot_theme.CATEGORICAL[0]


def _wave_plot(title: str) -> pg.PlotWidget:
    w = pg.PlotWidget(title=title)
    w.plotItem.setDownsampling(ds=1, auto=False)      # overlaid snippets repeat the time axis (see SpikePlot)
    w.plotItem.setClipToView(False)
    w.setLabel("bottom", "Time from detection (ms)")
    w.setLabel("left", "Amplitude (µV)")
    w.showGrid(x=True, y=True, alpha=0.15)
    return w


@register_window(BLOCK_NAME)
class TemplateRealignWindow(SettingsPlotWindow):
    size = (1300, 780)

    def build_plot(self, panel: QWidget):
        self.unit_combo = QComboBox()
        self.unit_combo.setMinimumContentsLength(10)
        self.unit_combo.currentIndexChanged.connect(lambda *_: self.redraw())
        self.info.setWordWrap(True)
        self.before = _wave_plot("As detected")
        self.after = _wave_plot("Realigned")
        self.after.setYLink(self.before)
        self.after.setXLink(self.before)
        self.hist = pg.PlotWidget(title="How far each spike moved")
        self.hist.setLabel("bottom", "Shift (ms)")
        self.hist.setLabel("left", "Spikes")
        for side in ("bottom", "left"):
            self.hist.getAxis(side).enableAutoSIPrefix(False)     # plain ms (not "×0.001")
        top = QSplitter(Qt.Horizontal)
        top.addWidget(self.before)
        top.addWidget(self.after)
        split = QSplitter(Qt.Vertical)
        split.addWidget(top)
        split.addWidget(self.hist)
        split.setSizes([480, 200])
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(4, 0, 4, 4)
        lay.addLayout(controls_row("Unit", self.unit_combo))
        lay.addWidget(self.info)
        lay.addWidget(split, 1)

    def draw(self, view):
        if not hasattr(self, "hist"):
            return
        for w in (self.before, self.after, self.hist):
            w.plotItem.clear()
        if not isinstance(view, RealignView) or not view.units:
            self.info.setText("waiting for the result…")
            return
        keep_choice(self.unit_combo, [f"{u} ({lab})" if lab and lab != "unsorted" else u
                                      for u, lab in zip(view.units, view.labels)])
        i = self.unit_combo.currentIndex()
        if not 0 <= i < len(view.units):
            return
        t = view.t_ms
        for plot, waves, tpl, color in ((self.before, view.before[i], view.templates_before[i], BEFORE),
                                        (self.after, view.after[i], view.templates_after[i], AFTER)):
            c = pg.mkColor(color)
            c.setAlpha(55)
            if len(waves):
                x, y = snippets_path(t, waves)
                plot.plot(x, y, pen=pg.mkPen(c), connect="finite")
            plot.plot(t, tpl, pen=pg.mkPen(plot_theme.DARK, width=2.5), name="template")
            plot.addLine(x=0, pen=pg.mkPen((150, 150, 150), style=Qt.DashLine))
        s = np.asarray(view.shifts_ms[i], float)
        if len(s):
            step = (t[1] - t[0]) if len(t) > 1 else 0.033
            lo, hi = float(s.min()) - step / 2, float(s.max()) + step / 2
            edges = np.arange(lo, hi + step, step) if hi > lo else np.array([lo, lo + step])
            cnt, edges = np.histogram(s, bins=edges)
            self.hist.addItem(pg.BarGraphItem(x0=edges[:-1], x1=edges[1:], y0=0, y1=cnt, brush=pg.mkBrush(AFTER),
                                              pen=None))
        self.hist.addLine(x=0, pen=pg.mkPen(plot_theme.DARK, style=Qt.DashLine))
        self.info.setText(view.texts[i] if i < len(view.texts) else "")
