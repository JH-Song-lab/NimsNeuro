"""Spike Detection part: stacked channel traces, each with its own draggable threshold lines and spike boxes.

Shows any set of channels (all of them, or the chosen ones). Every channel row has
    the trace (offset by -spacing × row, like the Signal Viewer)
    its threshold line(s) at row offset + threshold (drag one: thresholdMoved / thresholdFinished with
    the channel and the value relative to the channel's zero line, in µV)
    spike boxes over the detected spikes (coloured by cluster if the spikes are ClusterData)
    a click band: clicking a row makes its channel current (rowClicked)
The left axis names each row with its spike count. With a single row the y range follows the trace and
its thresholds (no spacing). Wheel / keys page through time and rows (nims/gui/widgets/time_nav.py).
New data replaces the curves in place: zoom, time view and spacing are kept.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QLabel, QScrollBar, QVBoxLayout, QWidget

from nims.data import ClusterData, SignalData, SpikeData

from .. import plot_theme
from ..scopes.plot_helpers import controls_row, fast_plot
from ..scopes.traces import auto_spacing
from ..widgets.spacing_spin import SpacingSpinBox, next_spacing
from ..widgets.time_nav import TimeNav
from .signal_viewer_traces import BAD_PEN, ChannelBand

SPIKE_BRUSH = QColor(0, 100, 255, 80)     # legacy SpikeRegionItem colour
DEFAULT_VIEW_S = 10.0
LABELS_UP_TO = 4          # threshold lines carry a value label when this few rows are shown


class ThresholdLine(pg.InfiniteLine):
    """Legacy ThresholdLine: horizontal, faint dark grey, strong on hover, draggable."""

    def __init__(self, name: str):
        super().__init__(angle=0, movable=True, pen=pg.mkPen(QColor(38, 50, 56, 150), width=1),
                         hoverPen=pg.mkPen(QColor(plot_theme.DARK), width=2))
        self.name = name
        self.offset = 0.0     # the row's zero line (stacked channels)
        self.row = 0
        self.label = pg.InfLineLabel(self, text="", position=0.03, anchors=[(0, 1), (0, 1)],
                                     color=plot_theme.DARK)
        self.sigPositionChanged.connect(lambda *_: self._relabel())

    def _relabel(self):
        self.label.setText(f"{self.name}: {self.value() - self.offset:.1f} µV")

    def set_value_quietly(self, v: float):
        """Move the line without emitting a drag-finished signal (and not while the user drags it)."""
        if self.moving:
            return
        self.blockSignals(True)
        self.setValue(v)
        self.blockSignals(False)
        self._relabel()


class DetectionTraces(QWidget):
    rowClicked = Signal(object)                       # channel id
    thresholdMoved = Signal(object, str, float)       # channel, "high"/"low", µV (while dragging)
    thresholdFinished = Signal(object, str, float)    # drag released
    SCALE = 1000

    def __init__(self, parent=None):
        super().__init__(parent)
        self.x: SignalData | None = None
        self.shown: list = []                 # channel ids, top to bottom
        self.current = None
        self.spacing: float | None = None
        self.curves: list[pg.PlotDataItem] = []
        self.bands: list[ChannelBand] = []
        self.lines: dict = {}                 # (channel, "high"/"low") -> ThresholdLine
        self.spike_item: pg.BarGraphItem | None = None
        self._spike_rows = None
        self._levels: dict = {}               # channel -> (mode, high µV, low µV)
        self._t = np.zeros(0)

        self.plot = pg.PlotWidget()
        fast_plot(self.plot)
        self.plot.setLabel("bottom", "Time", units="s")
        self.spin = SpacingSpinBox()
        self.spin.valueChanged.connect(self.set_spacing)
        self.spin_label = QLabel("Channel spacing")
        self.scroll_h = QScrollBar(Qt.Horizontal)
        self.scroll_h.valueChanged.connect(self._scroll_h)
        self.plot.plotItem.sigXRangeChanged.connect(self._x_changed)
        self.nav = TimeNav(self.plot, y_step=lambda: self.spacing or 1.0)
        self.plot.installEventFilter(self)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.controls = controls_row(self.spin_label, self.spin)
        lay.addLayout(self.controls)
        lay.addWidget(self.plot, 1)
        lay.addWidget(self.scroll_h)

    # data ----------------------------------------------------------------------------------
    def set_data(self, x: SignalData, shown: list, levels: dict, spikes: SpikeData | None, current=None):
        """Draw channels `shown` of `x`; levels: {channel: (mode, high µV, low µV)} (NaN hides a line)."""
        first = self.x is None
        view = None if first else self.plot.viewRange()
        same_rows = list(shown) == self.shown and self.x is not None and x.n_samples == self.x.n_samples
        self.x, self.shown, self.current = x, list(shown), current
        self._t = x.time()
        n_all = x.n_channels
        bad = set(x.bad_channels)
        if self.spacing is None:
            rows = [x.row_of(c) for c in self.shown] or [0]
            self.spacing = auto_spacing(x.data[rows])
        while len(self.curves) > len(self.shown):
            self.plot.removeItem(self.curves.pop())
        while len(self.bands) > len(self.shown):
            self.plot.removeItem(self.bands.pop())
        for i, ch in enumerate(self.shown):
            r = x.row_of(ch)
            pen = BAD_PEN if ch in bad else pg.mkPen(plot_theme.channel_color(r, n_all))
            if i < len(self.curves):
                self.curves[i].setData(self._t, x.data[r])
                self.curves[i].setPen(pen)
            else:
                self.curves.append(self.plot.plot(self._t, x.data[r], pen=pen))
            if i >= len(self.bands):
                band = ChannelBand(i)
                band.sigClicked.connect(lambda row: self._row_clicked(row))
                self.plot.addItem(band)
                self.bands.append(band)
            self.bands[i].set_state(selected=ch == current and len(self.shown) > 1, bad=ch in bad)
        self._levels = {ch: lv for ch, lv in levels.items() if ch in set(self.shown) and ch not in bad}
        self._draw_lines()
        self._draw_spikes(spikes)
        self.set_spacing(self.spacing, keep_view=True)
        t0, t1 = self._t_span()
        if first or not same_rows:
            if first:
                self.plot.setXRange(t0, min(t1, t0 + DEFAULT_VIEW_S), padding=0)
            self._reset_y()
        if not first:
            (xa, xb) = view[0]
            xa, xb = max(t0, xa), min(t1, xb)
            if xb <= xa:
                xa, xb = t0, min(t1, t0 + DEFAULT_VIEW_S)
            self.plot.setXRange(xa, xb, padding=0)
        self.set_counts(spikes)

    def single(self) -> bool:
        return len(self.shown) == 1

    def offset(self, i: int) -> float:
        return 0.0 if self.single() else -(self.spacing or 1.0) * i

    def _t_span(self):
        return (float(self._t[0]), float(self._t[-1])) if len(self._t) > 1 else (0.0, 1.0)

    # threshold lines ------------------------------------------------------------------------
    def _draw_lines(self):
        want = {}
        for i, ch in enumerate(self.shown):
            mode, hi, lo = self._levels.get(ch, (None, np.nan, np.nan))
            for which, v, on in (("high", hi, mode in ("High", "Both")), ("low", lo, mode in ("Low", "Both"))):
                if on and v is not None and np.isfinite(v):
                    want[(ch, which)] = (i, float(v))
        for key in [k for k in self.lines if k not in want]:
            self.plot.removeItem(self.lines.pop(key))
        labelled = len(self.shown) <= LABELS_UP_TO
        for (ch, which), (i, v) in want.items():
            line = self.lines.get((ch, which))
            if line is None:
                line = ThresholdLine("High" if which == "high" else "Low")
                line.setZValue(20)
                line.sigPositionChanged.connect(lambda l, c=ch, w=which: self._line_moved(l, c, w, False))
                line.sigPositionChangeFinished.connect(lambda l, c=ch, w=which: self._line_moved(l, c, w, True))
                self.plot.addItem(line, ignoreBounds=True)
                self.lines[(ch, which)] = line
            line.row = i
            line.label.setVisible(labelled)
            line.offset = self.offset(i)
            line.set_value_quietly(line.offset + v)

    def _line_moved(self, line, ch, which, finished):
        value = float(line.value()) - line.offset
        (self.thresholdFinished if finished else self.thresholdMoved).emit(ch, which, value)

    # spike boxes ----------------------------------------------------------------------------
    def _draw_spikes(self, spikes):
        if self.spike_item is not None:
            self.plot.removeItem(self.spike_item)
            self.spike_item = None
        self._spike_rows = None
        if spikes is None or spikes.n_spikes == 0 or not self.shown:
            return
        index = {c: i for i, c in enumerate(self.shown)}
        rows = np.array([index.get(c, -1) for c in spikes.spike_channel.tolist()], dtype=int)
        keep = rows >= 0
        if not keep.any():
            return
        start = spikes.peak_times[keep] - spikes.pre / spikes.fs
        width = np.full(int(keep.sum()), (spikes.pre + spikes.post) / spikes.fs)
        kw = {"brush": pg.mkBrush(SPIKE_BRUSH)}
        if isinstance(spikes, ClusterData) and len(spikes.labels) == spikes.n_spikes:
            labels = spikes.labels[keep]
            hues = max(int(labels.max()) + 1, 6) if len(labels) else 6
            kw = {"brushes": [pg.mkBrush(plot_theme.channel_color(int(k), hues, alpha=110)) if k >= 0
                              else pg.mkBrush(SPIKE_BRUSH) for k in labels.tolist()]}
        self._spike_rows = rows[keep]
        self.spike_item = pg.BarGraphItem(x0=start, width=width, y0=np.zeros(len(start)), height=np.ones(len(start)),
                                          pen=pg.mkPen(None), **kw)
        self.spike_item.setZValue(5)
        self.plot.addItem(self.spike_item, ignoreBounds=True)

    def set_counts(self, spikes):
        """Row names with spike counts on the left axis."""
        x = self.x
        if x is None:
            return
        counts = spikes.counts() if spikes is not None else {}
        bad = set(x.bad_channels)
        dur = max(x.n_samples / x.fs, 1e-9)
        ticks = []
        for i, ch in enumerate(self.shown):
            name = x.channel_label(x.row_of(ch))
            if ch in bad:
                text = f"{name} (bad)"
            elif spikes is None:
                text = name
            else:
                n = counts.get(ch, 0)
                text = f"{name}  {n} ({n / dur:.1f} Hz)"
            ticks.append((self.offset(i), text))
        self.plot.getAxis("left").setTicks([ticks])

    # spacing / ranges --------------------------------------------------------------------------
    def set_spacing(self, value: float, keep_view: bool = False):
        if self.x is None:
            return
        self.spacing = s = float(value)
        single = self.single()
        # Shift+wheel: rows when stacked, amplitude zoom on a single trace
        self.nav.y_step = None if single else (lambda: self.spacing or 1.0)
        self.spin.setVisible(not single)
        self.spin_label.setVisible(not single)
        for i, c in enumerate(self.curves):
            c.setPos(0, self.offset(i))
        for i, b in enumerate(self.bands):
            b.setRegion([self.offset(i) - s / 2, self.offset(i) + s / 2])
            b.setVisible(not single)
        for (ch, which), line in self.lines.items():
            v = line.value() - line.offset
            line.offset = self.offset(line.row)
            line.set_value_quietly(line.offset + v)
        if self.spike_item is not None:
            if single:
                lo, hi = self._single_range()
                self.spike_item.setOpts(y0=np.full(len(self._spike_rows), lo), height=np.full(len(self._spike_rows), hi - lo))
            else:
                self.spike_item.setOpts(y0=-s * self._spike_rows - s / 2, height=np.full(len(self._spike_rows), s))
        n = len(self.shown)
        t0, t1 = self._t_span()
        if single:
            lo, hi = self._single_range()
            pad = 2 * (hi - lo)
            self.plot.setLimits(xMin=t0, xMax=t1, yMin=lo - pad, yMax=hi + pad)
        else:
            self.plot.setLimits(xMin=t0, xMax=t1, yMin=(-n - 2) * s, yMax=3 * s)
        self.set_counts_axis_only()
        if self.spin.value() != s:
            self.spin.blockSignals(True)
            self.spin.setValue(s)
            self.spin.blockSignals(False)
        if not keep_view:
            self._reset_y()

    def set_counts_axis_only(self):
        """Move the axis names to the new row offsets (texts unchanged)."""
        ax = self.plot.getAxis("left")
        levels = getattr(ax, "_tickLevels", None)
        if levels:
            ax.setTicks([[(self.offset(i), t) for i, (_, t) in enumerate(levels[0])]])

    def _single_range(self) -> tuple[float, float]:
        x = self.x
        if x is None or not self.shown:
            return -1.0, 1.0
        y = x.data[x.row_of(self.shown[0])]
        step = max(1, len(y) // 200_000)
        lo, hi = (float(v) for v in np.percentile(y[::step], [0.01, 99.99])) if len(y) else (-1.0, 1.0)
        mode, h, l = self._levels.get(self.shown[0], (None, np.nan, np.nan))
        for v in (h, l):
            if v is not None and np.isfinite(v):
                lo, hi = min(lo, v), max(hi, v)
        pad = 0.1 * (hi - lo or 1.0)
        return lo - pad, hi + pad

    def _reset_y(self):
        n = len(self.shown)
        if self.single():
            self.plot.setYRange(*self._single_range(), padding=0)
        elif n:
            s = self.spacing
            self.plot.setYRange(-(min(n, 16) - 0.5) * s, 0.5 * s, padding=0.02)

    def eventFilter(self, obj, e):
        if e.type() == e.Type.KeyPress and e.key() in (Qt.Key_Plus, Qt.Key_Equal, Qt.Key_Minus) \
                and self.spacing is not None and not self.single():
            self.set_spacing(next_spacing(self.spacing, e.key() != Qt.Key_Minus), keep_view=True)
            return True
        return super().eventFilter(obj, e)

    # selection ----------------------------------------------------------------------------------
    def _row_clicked(self, row: int):
        if 0 <= row < len(self.shown):
            self.set_current(self.shown[row])
            self.rowClicked.emit(self.shown[row])

    def set_current(self, ch):
        self.current = ch
        for i, b in enumerate(self.bands):
            b.set_state(selected=i < len(self.shown) and self.shown[i] == ch and not self.single())
        for (c, _), line in self.lines.items():
            line.setPen(pg.mkPen(QColor(38, 50, 56, 220 if c == ch else 110), width=1.6 if c == ch else 1))

    # scrollbar -----------------------------------------------------------------------------------
    def _x_changed(self, _vb, rng):
        a, b = rng
        span = b - a
        t0, t1 = self._t_span()
        self.scroll_h.blockSignals(True)
        self.scroll_h.setPageStep(max(1, int(span * self.SCALE)))
        self.scroll_h.setRange(int(t0 * self.SCALE), int(max(t0, t1 - span) * self.SCALE))
        self.scroll_h.setValue(int(a * self.SCALE))
        self.scroll_h.blockSignals(False)

    def _scroll_h(self, v):
        a = v / self.SCALE
        self.plot.setXRange(a, a + self.scroll_h.pageStep() / self.SCALE, padding=0)
