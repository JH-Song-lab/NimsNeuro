"""Scope: all channels stacked with a vertical offset (legacy "All Channels" tab, nPlotWidget).

+ / - keys and the spacing box step the channel spacing finely for small values, coarsely for large ones
(10 µV below 100, 50 below 500, 100 below 1000, 500 below 5000; see nims/gui/widgets/spacing_spin.py).
Artifacts (bad intervals) are red bands behind the traces; bad channels are grey.
Wheel / arrow keys page through time and channels (nims/gui/widgets/time_nav.py).
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QScrollBar, QVBoxLayout, QWidget, QHBoxLayout

from nims.data import SignalData

from ..widgets.spacing_spin import SpacingSpinBox, next_spacing
from ..widgets.time_nav import TimeNav

from .. import plot_theme
from .plot_helpers import channel_color, controls_row, fast_plot
from .registry import register_scope


def auto_spacing(data: np.ndarray) -> float:
    """A spacing that keeps typical traces apart: 10 × median robust std, rounded to 50 µV."""
    if data.size == 0:
        return 500.0
    sample = data[:, :: max(1, data.shape[1] // 20000)]
    mad = np.median(np.abs(sample - np.median(sample, axis=1, keepdims=True)), axis=1) * 1.4826
    s = float(np.median(mad) * 10)
    return max(50.0, round(s / 50) * 50) if np.isfinite(s) and s > 0 else 500.0


BAD_PEN = (150, 150, 150)  # bad channels: grey, as in the Signal Viewer


class TracesScope(QWidget):
    SCALE = 1000

    def __init__(self, data: SignalData, parent=None):
        super().__init__(parent)
        self.data = data
        self.t = data.time()
        self.spacing = auto_spacing(data.data)

        self.plot = pg.PlotWidget()
        fast_plot(self.plot)
        self.plot.setLabel("bottom", "Time", units="s")
        self.plot.setLabel("left", "Channel")
        self.items = []
        self.bad_regions = []
        self._make_items()

        self.spin = SpacingSpinBox()
        self.spin.setValue(self.spacing)
        self.spin.valueChanged.connect(self.set_spacing)

        self.scroll_h = QScrollBar(Qt.Horizontal)
        self.scroll_v = QScrollBar(Qt.Vertical)
        self.scroll_v.setInvertedAppearance(True)
        self.scroll_h.valueChanged.connect(self._scroll_h)
        self.scroll_v.valueChanged.connect(self._scroll_v)
        self.plot.plotItem.sigXRangeChanged.connect(self._x_changed)
        self.plot.plotItem.sigYRangeChanged.connect(self._y_changed)

        lay = QVBoxLayout(self)
        lay.addLayout(controls_row("Channel spacing", self.spin, "( wheel: time · Shift+wheel / ↑↓: channels · Ctrl+wheel: zoom · + / −: spacing )"))
        row = QHBoxLayout()
        row.addWidget(self.plot)
        row.addWidget(self.scroll_v)
        lay.addLayout(row)
        lay.addWidget(self.scroll_h)
        self.setFocusPolicy(Qt.StrongFocus)
        self.plot.installEventFilter(self)
        self.nav = TimeNav(self.plot, y_step=lambda: self.spacing)

        self.set_spacing(self.spacing)
        t0, t1 = (self.t[0], self.t[-1]) if len(self.t) else (0, 1)
        self.plot.setXRange(t0, min(t1, t0 + 10), padding=0)

    def _make_items(self):
        for item in self.items:
            self.plot.removeItem(item)
        n = self.data.n_channels
        self.items = [self.plot.plot(self.t, self.data.data[i], pen=self._pen(i)) for i in range(n)]
        self._mark_bad_intervals()

    def _pen(self, i: int):
        bad = self.data.channels[i] in set(self.data.bad_channels)
        return pg.mkPen(BAD_PEN) if bad else pg.mkPen(channel_color(i, self.data.n_channels))

    def _mark_bad_intervals(self):
        """Artifacts (bad intervals) as red bands behind the traces."""
        for r in self.bad_regions:
            self.plot.removeItem(r)
        self.bad_regions = [plot_theme.artifact_region(a, b) for a, b in self.data.bad_intervals]
        for r in self.bad_regions:
            r.setZValue(-20)
            self.plot.addItem(r)

    def update_data(self, data: SignalData):
        """Live update: new samples in place; spacing and the visible range are kept."""
        same = data.n_channels == self.data.n_channels
        self.data = data
        self.t = data.time()
        if same:
            for i, item in enumerate(self.items):
                item.setData(self.t, data.data[i])
                item.setPen(self._pen(i))
            self._mark_bad_intervals()
        else:
            self._make_items()
        self.set_spacing(self.spacing)

    # spacing ----------------------------------------------------------------
    def set_spacing(self, value: float):
        self.spacing = float(value)
        for i, item in enumerate(self.items):
            item.setPos(0, -self.spacing * i)  # move the curve instead of recomputing its data
        n = len(self.items)
        bad = set(self.data.bad_channels)
        self.plot.getAxis("left").setTicks([[(-self.spacing * i, self.data.channel_label(i)
                                              + (" (bad)" if self.data.channels[i] in bad else ""))
                                             for i in range(n)]])
        self.y_min, self.y_max = (-n - 2) * self.spacing, self.spacing * 3
        t0, t1 = (self.t[0], self.t[-1]) if len(self.t) else (0, 1)
        self.plot.setLimits(xMin=t0, xMax=t1, yMin=self.y_min, yMax=self.y_max)
        if self.spin.value() != self.spacing:
            self.spin.blockSignals(True)
            self.spin.setValue(self.spacing)
            self.spin.blockSignals(False)

    def _spacing_key(self, e) -> bool:
        if e.key() not in (Qt.Key_Plus, Qt.Key_Equal, Qt.Key_Minus):
            return False
        self.set_spacing(next_spacing(self.spacing, e.key() != Qt.Key_Minus))
        return True

    def eventFilter(self, obj, e):
        if e.type() == e.Type.KeyPress and self._spacing_key(e):
            return True
        return super().eventFilter(obj, e)

    def keyPressEvent(self, e):
        if not self._spacing_key(e):
            super().keyPressEvent(e)

    # scrollbars (legacy nPlotWidget behaviour) ----------------------------------
    def _x_changed(self, _vb, rng):
        a, b = rng
        span = b - a
        t0, t1 = (self.t[0], self.t[-1]) if len(self.t) else (0, 1)
        self.scroll_h.blockSignals(True)
        self.scroll_h.setPageStep(max(1, int(span * self.SCALE)))
        self.scroll_h.setRange(int(t0 * self.SCALE), int(max(t0, t1 - span) * self.SCALE))
        self.scroll_h.setValue(int(a * self.SCALE))
        self.scroll_h.blockSignals(False)

    def _y_changed(self, _vb, rng):
        a, b = rng
        span = b - a
        self.scroll_v.blockSignals(True)
        self.scroll_v.setPageStep(max(1, int(span)))
        self.scroll_v.setRange(int(self.y_min), int(max(self.y_min, self.y_max - span)))
        self.scroll_v.setValue(int(a))
        self.scroll_v.blockSignals(False)

    def _scroll_h(self, v):
        a = v / self.SCALE
        self.plot.setXRange(a, a + self.scroll_h.pageStep() / self.SCALE, padding=0)

    def _scroll_v(self, v):
        self.plot.setYRange(v, v + self.scroll_v.pageStep(), padding=0)


@register_scope("Traces (all channels)", SignalData, order=10)
def open_traces(data: SignalData, title: str, parent):
    return TracesScope(data, parent)
