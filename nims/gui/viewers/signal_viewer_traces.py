"""Signal Viewer "All Channels" tab: stacked traces that update in place (legacy nPlotWidget).

Legacy behaviour kept:
  * channel i drawn at -spacing × i; + / - keys change the spacing by 500 µV (adjustChan2Chan)
  * horizontal / vertical scrollbars synced with the view (nPlotWidget.xRangeChanged / yRangeChanged)
  * a clickable band per channel that selects and highlights it (ChannelRegionItem + channelSelected)
  * spike boxes over the traces (SpikeRegionItem): [peak - pre, peak + post] × channel band
Added: spike boxes coloured by cluster (ClusterData), bad intervals shaded, bad channels greyed.
New data (upstream parameter change) is swapped in without touching zoom, scroll or spacing.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import QDoubleSpinBox, QHBoxLayout, QLabel, QScrollBar, QVBoxLayout, QWidget

from nims.data import ClusterData, SignalData, SpikeData

from ..scopes.plot_helpers import controls_row, fast_plot
from ..scopes.traces import SPACING_STEP, auto_spacing

LEGACY_VIEW_S = 10.0                       # nPlotWidget initial x range
BAND_BRUSH = QColor(0, 0, 0, 1)            # ChannelRegionItem.unselect
BAND_SELECTED = QColor(128, 128, 128, 50)  # ChannelRegionItem.select / hover
BAND_BAD = QBrush(QColor(150, 150, 150, 70), Qt.BDiagPattern)  # bad channel: hatched band
SPIKE_BRUSH = QColor(0, 100, 255, 80)      # SpikeRegionItem
BAD_INTERVAL_BRUSH = QColor(229, 57, 53, 45)
BAD_PEN = pg.mkPen((150, 150, 150))
_CLEAR = QColor(0, 0, 0, 0)


class ChannelBand(pg.LinearRegionItem):
    """Horizontal band behind one channel; a left click selects the channel (legacy ChannelRegionItem)."""

    sigClicked = Signal(int)

    def __init__(self, row: int):
        super().__init__(orientation="horizontal", movable=False, brush=BAND_BRUSH, pen=_CLEAR,
                         hoverBrush=BAND_SELECTED, hoverPen=_CLEAR)
        self.row = row
        self.bad = False
        self.selected = False
        self.setZValue(-10)

    def set_state(self, selected: bool | None = None, bad: bool | None = None):
        if selected is not None:
            self.selected = selected
        if bad is not None:
            self.bad = bad
        self.setBrush(BAND_SELECTED if self.selected else BAND_BAD if self.bad else BAND_BRUSH)
        self.update()

    def mouseClickEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            ev.accept()
            self.sigClicked.emit(self.row)
        else:
            ev.ignore()

    def hoverEvent(self, ev):  # hover highlight without grabbing drags (panning still works)
        self.setMouseHover(not ev.isExit() and ev.acceptClicks(Qt.LeftButton))


def spike_boxes(x: SignalData, spikes: SpikeData | None):
    """(row, start, width, brushes) arrays of the spike boxes that fall on channels of `x`."""
    if spikes is None or spikes.n_spikes == 0:
        return None
    index = {c: i for i, c in enumerate(x.channels)}
    rows = np.array([index.get(c, -1) for c in spikes.spike_channel.tolist()], dtype=int)
    keep = rows >= 0
    if not keep.any():
        return None
    start = spikes.peak_times[keep] - spikes.pre / spikes.fs
    width = np.full(int(keep.sum()), (spikes.pre + spikes.post) / spikes.fs)
    if isinstance(spikes, ClusterData) and len(spikes.labels) == spikes.n_spikes:
        labels = spikes.labels[keep]
        hues = max(int(labels.max()) + 1, 1) if len(labels) else 1
        brushes = [pg.mkBrush(pg.intColor(int(k), hues=max(hues, 6), alpha=110)) if k >= 0 else pg.mkBrush(SPIKE_BRUSH)
                   for k in labels.tolist()]
    else:
        brushes = None
    return rows[keep], start, width, brushes


class StackedTraces(QWidget):
    channelClicked = Signal(int)   # data row
    SCALE = 1000

    def __init__(self, parent=None):
        super().__init__(parent)
        self.data: SignalData | None = None
        self.t = np.zeros(0)
        self.spacing: float | None = None
        self.selected_row: int | None = None
        self.curves: list[pg.PlotDataItem] = []
        self.bands: list[ChannelBand] = []
        self.bad_regions: list[pg.LinearRegionItem] = []
        self.spike_item: pg.BarGraphItem | None = None
        self._spike_rows = None
        self.y_min, self.y_max = -1.0, 1.0

        self.plot = pg.PlotWidget()
        fast_plot(self.plot)
        self.plot.setLabel("bottom", "Time", units="s")
        self.spin = QDoubleSpinBox()
        self.spin.setRange(1, 1e7)
        self.spin.setDecimals(0)
        self.spin.setSingleStep(SPACING_STEP)
        self.spin.setSuffix(" µV")
        self.spin.setKeyboardTracking(False)
        self.spin.valueChanged.connect(self.set_spacing)
        self.info = QLabel()
        self.info.setStyleSheet("color:#607d8b;")

        self.scroll_h = QScrollBar(Qt.Horizontal)
        self.scroll_v = QScrollBar(Qt.Vertical)
        self.scroll_v.setInvertedAppearance(True)
        self.scroll_h.valueChanged.connect(self._scroll_h)
        self.scroll_v.valueChanged.connect(self._scroll_v)
        self.plot.plotItem.sigXRangeChanged.connect(self._x_changed)
        self.plot.plotItem.sigYRangeChanged.connect(self._y_changed)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.addLayout(controls_row("Channel spacing", self.spin, "( + / − keys, click a channel to select it )",
                                   self.info))
        row = QHBoxLayout()
        row.addWidget(self.plot)
        row.addWidget(self.scroll_v)
        lay.addLayout(row)
        lay.addWidget(self.scroll_h)
        self.setFocusPolicy(Qt.StrongFocus)
        self.plot.installEventFilter(self)

    # data ---------------------------------------------------------------------------
    def set_data(self, x: SignalData, spikes: SpikeData | None = None):
        """Show `x` (and optional spikes). Keeps zoom / scroll / spacing / selection when replacing data."""
        first = self.data is None
        view = None if first else self.plot.viewRange()
        self.data = x
        self.t = x.time()
        n = x.n_channels
        if self.spacing is None:
            self.spacing = auto_spacing(x.data)
        bad = set(x.bad_channels)

        while len(self.curves) > n:
            self.plot.removeItem(self.curves.pop())
        while len(self.bands) > n:
            self.plot.removeItem(self.bands.pop())
        for i in range(n):
            pen = BAD_PEN if x.channels[i] in bad else pg.mkPen((i, max(n, 1)))
            if i < len(self.curves):
                self.curves[i].setData(self.t, x.data[i])
                self.curves[i].setPen(pen)
            else:
                self.curves.append(self.plot.plot(self.t, x.data[i], pen=pen))
            if i >= len(self.bands):
                band = ChannelBand(i)
                band.sigClicked.connect(self._band_clicked)
                self.plot.addItem(band)
                self.bands.append(band)
            self.bands[i].set_state(selected=(i == self.selected_row), bad=x.channels[i] in bad)
        if self.selected_row is not None and self.selected_row >= n:
            self.selected_row = None

        for r in self.bad_regions:
            self.plot.removeItem(r)
        self.bad_regions = []
        for a, b in x.bad_intervals:
            r = pg.LinearRegionItem(values=(a, b), orientation="vertical", movable=False, brush=BAD_INTERVAL_BRUSH,
                                    pen=_CLEAR)
            r.setZValue(-20)
            self.plot.addItem(r)
            self.bad_regions.append(r)

        if self.spike_item is not None:
            self.plot.removeItem(self.spike_item)
            self.spike_item = None
        boxes = spike_boxes(x, spikes)
        self._spike_rows = None
        if boxes is not None:
            rows, start, width, brushes = boxes
            self._spike_rows = rows
            kw = {"brushes": brushes} if brushes is not None else {"brush": pg.mkBrush(SPIKE_BRUSH)}
            self.spike_item = pg.BarGraphItem(x0=start, width=width, y0=np.zeros(len(rows)),
                                              height=np.ones(len(rows)), pen=pg.mkPen(None), **kw)
            self.spike_item.setZValue(5)
            self.plot.addItem(self.spike_item)
        n_sp = 0 if boxes is None else len(boxes[0])
        extra = []
        if spikes is not None:
            extra.append(f"{n_sp} spikes" + (" (coloured by cluster)" if isinstance(spikes, ClusterData) else ""))
        if x.bad_intervals:
            extra.append(f"{len(x.bad_intervals)} bad intervals")
        if bad:
            extra.append(f"bad ch: {', '.join(map(str, x.bad_channels))}")
        self.info.setText("   ".join(extra))

        self.set_spacing(self.spacing)
        t0, t1 = self._t_span()
        if first:
            self.plot.setXRange(t0, min(t1, t0 + LEGACY_VIEW_S), padding=0)
            self.plot.setYRange(-(n - 0.5) * self.spacing, 0.5 * self.spacing, padding=0.02)
        else:
            (xa, xb), (ya, yb) = view
            xa, xb = max(t0, xa), min(t1, xb)
            if xb <= xa:  # the new data does not overlap the old view
                xa, xb = t0, min(t1, t0 + LEGACY_VIEW_S)
            self.plot.setXRange(xa, xb, padding=0)
            self.plot.setYRange(ya, yb, padding=0)

    def _t_span(self):
        return (float(self.t[0]), float(self.t[-1])) if len(self.t) > 1 else (0.0, 1.0)

    # spacing (legacy adjustChan2Chan) -------------------------------------------------
    def set_spacing(self, value: float):
        if self.data is None:
            return
        self.spacing = s = float(value)
        x = self.data
        n = len(self.curves)
        for i, c in enumerate(self.curves):
            c.setPos(0, -s * i)   # move the curve instead of recomputing its data
        for i, b in enumerate(self.bands):
            b.setRegion([-s * i - s / 2, -s * i + s / 2])
        if self.spike_item is not None:
            self.spike_item.setOpts(y0=-s * self._spike_rows - s / 2, height=np.full(len(self._spike_rows), s))
        bad = set(x.bad_channels)
        self.plot.getAxis("left").setTicks([[(-s * i, x.channel_label(i) + (" (bad)" if x.channels[i] in bad else ""))
                                             for i in range(n)]])
        self.y_min, self.y_max = (-n - 2) * s, s * 3
        t0, t1 = self._t_span()
        self.plot.setLimits(xMin=t0, xMax=t1, yMin=self.y_min, yMax=self.y_max)
        if self.spin.value() != s:
            self.spin.blockSignals(True)
            self.spin.setValue(s)
            self.spin.blockSignals(False)

    def _spacing_key(self, e) -> bool:
        if e.key() not in (Qt.Key_Plus, Qt.Key_Equal, Qt.Key_Minus) or self.spacing is None:
            return False
        step = -SPACING_STEP if e.key() == Qt.Key_Minus else SPACING_STEP
        if self.spacing + step > 0:
            self.set_spacing(self.spacing + step)
        return True

    def eventFilter(self, obj, e):
        if e.type() == e.Type.KeyPress and self._spacing_key(e):
            return True
        return super().eventFilter(obj, e)

    def keyPressEvent(self, e):
        if not self._spacing_key(e):
            super().keyPressEvent(e)

    # channel selection (legacy channelSelected) ------------------------------------------
    def _band_clicked(self, row: int):
        self.set_selected(row)
        self.channelClicked.emit(row)

    def set_selected(self, row: int | None):
        if self.selected_row is not None and self.selected_row < len(self.bands):
            self.bands[self.selected_row].set_state(selected=False)
        self.selected_row = row
        if row is not None and 0 <= row < len(self.bands):
            self.bands[row].set_state(selected=True)

    # scrollbars (legacy nPlotWidget) ----------------------------------------------------
    def _x_changed(self, _vb, rng):
        a, b = rng
        span = b - a
        t0, t1 = self._t_span()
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
