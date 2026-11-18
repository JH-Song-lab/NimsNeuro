"""Window of the Waveform metrics block (double-click the block): its settings on the left (units, polarity), on the
right the template (mean waveform) of the unit picked in the Unit box, with what was measured marked: the trough
and the peak (dots), the trough-to-peak time and the half-width (horizontal lines, labelled). "± SD" adds the band
of the unit's spikes. The line above the plot lists the unit's values. Choices only change the drawing and are
kept while the results change; the block attaches the templates to its table (WaveformMetricsView,
nims/modules/processor/spike/waveform_metrics.py), so the window computes nothing.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QComboBox, QVBoxLayout, QWidget

from nims.modules.processor.spike.waveform_metrics import BLOCK_NAME, WaveformMetricsView

from nims.framework.gui import plot_theme
from nims.framework.gui.windows.registry import register_window
from nims.framework.gui.windows.settings_plot_window import SettingsPlotWindow, controls_row, keep_choice

LINE = plot_theme.CATEGORICAL[0]
MARK = plot_theme.CATEGORICAL[1]


def _fmt(v, unit, nd=2):
    return f"{v:.{nd}f} {unit}" if isinstance(v, (int, float)) and np.isfinite(v) else "–"


@register_window(BLOCK_NAME)
class WaveformMetricsWindow(SettingsPlotWindow):
    def build_plot(self, panel: QWidget):
        self.unit_combo = QComboBox()
        self.unit_combo.setMinimumContentsLength(8)
        self.unit_combo.currentIndexChanged.connect(lambda *_: self.redraw())
        self.sd_box = QCheckBox("± SD")
        self.sd_box.setToolTip("The spread of the unit's spikes around the template")
        self.sd_box.setChecked(True)
        self.sd_box.toggled.connect(lambda *_: self.redraw())
        self.info.setWordWrap(True)
        self.plot = pg.PlotWidget()
        self.plot.setLabel("bottom", "Time from detection (ms)")
        self.plot.setLabel("left", "Amplitude (µV)")
        self.plot.showGrid(x=True, y=True, alpha=0.2)
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(4, 0, 4, 4)
        lay.addLayout(controls_row("Unit", self.unit_combo, self.sd_box))
        lay.addWidget(self.info)
        lay.addWidget(self.plot, 1)

    def draw(self, view):
        if not hasattr(self, "plot"):
            return
        item = self.plot.plotItem
        item.clear()
        if not isinstance(view, WaveformMetricsView) or not view.units:
            self.info.setText("waiting for the result…")
            return
        items = [f"{u} ({lab})" if lab else u for u, lab in zip(view.units, view.labels)]
        keep_choice(self.unit_combo, items)
        i = self.unit_combo.currentIndex()
        if not 0 <= i < len(view.units):
            return
        t, mean, sd = view.t_ms, view.templates[i].astype(float), view.sds[i].astype(float)
        if self.sd_box.isChecked():
            up = pg.PlotDataItem(t, mean + sd, pen=pg.mkPen(None))
            down = pg.PlotDataItem(t, mean - sd, pen=pg.mkPen(None))
            item.addItem(up)
            item.addItem(down)
            c = pg.mkColor(LINE)
            c.setAlpha(60)
            item.addItem(pg.FillBetweenItem(up, down, brush=pg.mkBrush(c)))
        mk = view.marks[i] or {}
        if "t" in mk:
            item.plot(mk["t"], mk["v"], pen=pg.mkPen(LINE, width=2.5), name="template")
        else:
            item.plot(t, mean, pen=pg.mkPen(LINE, width=2.5), name="template")
        row = view.rows[i]
        if mk.get("trough") and mk.get("peak"):
            (tt, vt), (tp, vp) = mk["trough"], mk["peak"]
            item.addItem(pg.ScatterPlotItem([tt, tp], [vt, vp], size=10, pen=pg.mkPen("w"), brush=pg.mkBrush(MARK)))
            if tp > tt:
                item.plot([tt, tp], [vp, vp], pen=pg.mkPen(MARK, width=1.5, style=Qt.DashLine),
                          name=f"trough to peak {_fmt(row['trough_to_peak_ms'], 'ms', 3)}")
            left, right, level = mk.get("half", (np.nan, np.nan, np.nan))
            if np.isfinite(left) and np.isfinite(right):
                item.plot([left, right], [level, level], pen=pg.mkPen(plot_theme.DARK, width=1.5),
                          name=f"half-width {_fmt(row['half_width_ms'], 'ms', 3)}")
        item.setTitle(f"Unit {view.units[i]}")
        self.info.setText(
            f"{row['spikes']} spikes · {row['polarity'] or '?'} · trough {_fmt(row['trough_uv'], 'µV', 1)}, "
            f"peak {_fmt(row['peak_uv'], 'µV', 1)} · trough to peak {_fmt(row['trough_to_peak_ms'], 'ms', 3)} · "
            f"half-width {_fmt(row['half_width_ms'], 'ms', 3)} · peak / trough {_fmt(row['peak_trough_ratio'], '', 2)}"
            f" · repolarization {_fmt(row['repolarization_slope'], 'µV/ms', 1)} · "
            f"recovery {_fmt(row['recovery_slope'], 'µV/ms', 1)}")
