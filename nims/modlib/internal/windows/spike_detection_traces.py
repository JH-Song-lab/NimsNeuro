"""Spike Detection part: stacked channel traces, each with its own draggable threshold lines and spike boxes.

Shows any set of channels (all of them, or the chosen ones). Every channel row has
    the trace (offset by -spacing × row, like the Signal view)
    its threshold line(s) at row offset + threshold (drag one: thresholdMoved / thresholdFinished with
    the channel and the value relative to the channel's zero line, in µV)
    spike marks over the detected spikes, only in the visible time range (nims/modlib/internal/widgets/spike_marks.py)
    a click band: clicking a row makes its channel current (rowClicked); double-click: rowDoubleClicked
The left axis names each row (counts are in the window's Channels tab); a µV scale in every row (lines at
±a, ±2a with numbers on the right axis; nims/modlib/internal/widgets/stack_scale.py) can be switched off. With a single row the y range
follows the trace and its thresholds and the axis is in µV. Wheel / keys page through time and rows
(nims/modlib/internal/widgets/time_nav.py). Measure (C) / Ctrl+click reads sample values (nims/modlib/internal/widgets/measure.py).

Speed: the view range is set before curves are added, and the curves are only replaced when the signal
or the shown channels change (a new threshold only redraws lines and spike marks), so pyqtgraph does not
downsample every channel's full recording again and again.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QCheckBox, QLabel, QScrollBar, QVBoxLayout, QWidget

from nims.api import ClusterData, SignalData, SpikeData
from nims.api.gui import link_time_axis, plot_theme
from nims.modlib.internal.plots.plot_helpers import controls_row, fast_plot
from nims.modlib.internal.widgets.auto_spacing import auto_spacing
from nims.modlib.internal.widgets.lazy_curve import LazyCurve
from nims.modlib.internal.widgets.measure import MeasureTool
from nims.modlib.internal.widgets.scrollbars import bar_range, show_range
from nims.modlib.internal.widgets.spacing_spin import SpacingSpinBox, next_spacing
from nims.modlib.internal.widgets.spike_marks import SpikeMarks
from nims.modlib.internal.widgets.stack_scale import StackScale
from nims.modlib.internal.widgets.time_nav import TimeNav
from nims.modlib.internal.widgets.trace_feed import TraceFeed
from nims.modlib.internal.windows.signal_viewer_traces import BAD_PEN, ChannelBand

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
    rowDoubleClicked = Signal(object)                 # channel id (the window switches all / one channel)
    thresholdMoved = Signal(object, str, float)       # channel, "high"/"low", µV (while dragging)
    thresholdFinished = Signal(object, str, float)    # drag released
    SCALE = 1000

    def __init__(self, parent=None):
        super().__init__(parent)
        self.x: SignalData | None = None
        self.shown: list = []                 # channel ids, top to bottom
        self.current = None
        self.spacing: float | None = None
        self.curves: list[pg.PlotDataItem] = []      # the shown rows, top to bottom
        self._curve_of: dict = {}                     # channel -> curve (one per channel, kept)
        self._pen_for: dict = {}                      # channel -> id of the signal its pen was set for
        self.bands: list[ChannelBand] = []
        self.lines: dict = {}                 # (channel, "high"/"low") -> ThresholdLine
        self._levels: dict = {}               # channel -> (mode, high µV, low µV)
        self._t = np.zeros(0)

        self.plot = pg.PlotWidget()
        fast_plot(self.plot)
        self.plot.setLabel("bottom", "Time", units="s")
        link_time_axis(self.plot)   # Link time (window header)
        self.plot.disableAutoRange()          # ranges are set explicitly (auto range re-scans every sample)
        self.marks = SpikeMarks(self.plot)
        self.scale = StackScale(self.plot)
        self.scale_box = QCheckBox("µV scale")
        self.scale_box.setChecked(True)
        self.scale_box.setToolTip("Reference lines in every channel's row, with µV numbers on the right")
        self.scale_box.toggled.connect(self._scale_toggled)
        self.plot.scene().sigMouseClicked.connect(self._scene_clicked)
        self.spin = SpacingSpinBox()
        self.spin.valueChanged.connect(self.set_spacing)
        self.spin_label = QLabel("Channel spacing")
        self.scroll_h = QScrollBar(Qt.Horizontal)
        self.scroll_h.valueChanged.connect(self._scroll_h)
        self.plot.plotItem.sigXRangeChanged.connect(self._x_changed)
        self.nav = TimeNav(self.plot, y_step=lambda: self.spacing or 1.0)
        # the curves' samples: from memory, or around the view (shown channels only) for a recording in its file
        self.feed = TraceFeed(self.plot.plotItem.getViewBox(), read="shown")
        self.plot.installEventFilter(self)
        self.measure = MeasureTool(self.plot, signal=lambda: self.x, row_at=self._row_at, offset_of=self._offset_of)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.controls = controls_row(self.spin_label, self.spin, self.scale_box, self.measure.button)
        lay.addLayout(self.controls)
        lay.addWidget(self.plot, 1)
        lay.addWidget(self.scroll_h)

    # data ----------------------------------------------------------------------------------
    def set_data(self, x: SignalData, shown: list, levels: dict, spikes: SpikeData | None, current=None):
        """Draw channels `shown` of `x`; levels: {channel: (mode, high µV, low µV)} (NaN hides a line)."""
        first = self.x is None
        view = None if first else self.plot.viewRange()
        new_signal = x is not self.x
        new_rows = list(shown) != self.shown
        was_single = self.single()
        self.x, self.shown, self.current = x, list(shown), current
        if new_signal:
            self.feed.set_signal(x)
            self._t = self.feed.t
        n_all = x.n_channels
        bad = set(x.bad_channels)
        if self.spacing is None:
            rows = [x.row_of(c) for c in self.shown] or [0]
            self.spacing = auto_spacing(x.data.view(rows=rows) if self.feed.lazy else x.data[rows])
        self._levels = {ch: lv for ch, lv in levels.items() if ch in set(self.shown) and ch not in bad}
        # the view first: curves added afterwards are downsampled for the visible window only
        t0, t1 = self._t_span()
        if first:
            xa, xb = t0, min(t1, t0 + DEFAULT_VIEW_S)
        else:
            xa, xb = max(t0, view[0][0]), min(t1, view[0][1])
            if xb <= xa:
                xa, xb = t0, min(t1, t0 + DEFAULT_VIEW_S)
        self.plot.setLimits(xMin=t0, xMax=t1)
        self.plot.setXRange(xa, xb, padding=0)
        if first or new_rows or was_single != self.single():
            self.set_spacing(self.spacing, keep_view=True)
            self._reset_y()
        if new_signal or new_rows:
            # one curve per channel stays in the plot (re-adding removed curves trips pyqtgraph); a channel
            # that is not shown is hidden and skips all work (lazy_curve.py); it is refilled only for a new signal
            shown = set(self.shown)
            for ch, c in self._curve_of.items():
                if ch not in shown:
                    c.hide_curve()
            self.curves = []
            feed = {}
            for ch in self.shown:
                c = self._curve_of.get(ch)
                if c is None:
                    c = self._curve_of[ch] = LazyCurve()
                    self.plot.addItem(c, ignoreBounds=True)   # bounds of every sample are never needed
                r = x.row_of(ch)
                if self._pen_for.get(ch) != id(x):
                    c.setPen(BAD_PEN if ch in bad else pg.mkPen(plot_theme.channel_color(r, n_all)))
                    self._pen_for[ch] = id(x)
                c.show_curve()
                feed[r] = c
                self.curves.append(c)
            self.feed.show(feed)
            while len(self.bands) > len(self.shown):
                self.plot.removeItem(self.bands.pop())
            for i, ch in enumerate(self.shown):
                if i >= len(self.bands):
                    band = ChannelBand(i)
                    band.sigClicked.connect(lambda row: self._row_clicked(row))
                    self.plot.addItem(band)
                    self.bands.append(band)
        for i, ch in enumerate(self.shown):
            self.bands[i].set_state(selected=ch == current and len(self.shown) > 1, bad=ch in bad)
        self._draw_lines()
        self.spin.set_unit("" if x.mixed_units() else x.unit)
        self.set_spacing(self.spacing, keep_view=True)
        self._draw_spikes(spikes)
        self.set_names()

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

    # spike marks --------------------------------------------------------------------------------
    def _draw_spikes(self, spikes):
        if spikes is None or spikes.n_spikes == 0 or not self.shown:
            self.marks.clear()
            return
        index = {c: i for i, c in enumerate(self.shown)}
        ids, inverse = np.unique(spikes.spike_channel, return_inverse=True)   # few ids, many spikes
        rows = np.array([index.get(c, -1) for c in ids.tolist()], dtype=int)[inverse]
        keep = rows >= 0
        labels = None
        if isinstance(spikes, ClusterData) and len(spikes.labels) == spikes.n_spikes:
            labels = spikes.labels[keep]
        self.marks.set_spikes(spikes.peak_times[keep] - spikes.pre / spikes.fs, (spikes.pre + spikes.post) / spikes.fs,
                              rows[keep], labels)

    def _mark_geometry(self, rows):
        if self.single():
            lo, hi = self._single_range()
            return np.full(len(rows), lo), np.full(len(rows), hi - lo)
        s = self.spacing or 1.0
        return -s * rows - s / 2, np.full(len(rows), s)

    def set_names(self):
        """Channel names on the left axis (stacked); µV numbers for a single trace."""
        x = self.x
        if x is None:
            return
        ax = self.plot.getAxis("left")
        if self.single():
            ax.setTicks(None)
            ax.setLabel(x.unit_of(self.shown[0]))
            return
        ax.setLabel("")
        bad = set(x.bad_channels)
        ax.setTicks([[(self.offset(i), x.channel_label(x.row_of(ch)) + (" (bad)" if ch in bad else ""))
                      for i, ch in enumerate(self.shown)]])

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
        self.scale_box.setVisible(not single)
        for i, c in enumerate(self.curves):
            c.setPos(0, self.offset(i))
        for i, b in enumerate(self.bands):
            b.setRegion([self.offset(i) - s / 2, self.offset(i) + s / 2])
            b.setVisible(not single)
        for (ch, which), line in self.lines.items():
            v = line.value() - line.offset
            line.offset = self.offset(line.row)
            line.set_value_quietly(line.offset + v)
        self.marks.set_geometry(self._mark_geometry)
        n = len(self.shown)
        t0, t1 = self._t_span()
        self.scale.update([self.offset(i) for i in range(n)], s, t0, t1, visible=not single)
        if single:
            lo, hi = self._single_range()
            pad = 2 * (hi - lo)
            self.plot.setLimits(xMin=t0, xMax=t1, yMin=lo - pad, yMax=hi + pad)
        else:
            self.plot.setLimits(xMin=t0, xMax=t1, yMin=(-n - 2) * s, yMax=3 * s)
        self.set_names()
        if self.spin.value() != s:
            self.spin.blockSignals(True)
            self.spin.setValue(s)
            self.spin.blockSignals(False)
        if not keep_view:
            self._reset_y()
        self.measure.refresh()

    # measuring (nims/modlib/internal/widgets/measure.py) ----------------------------------------
    def _row_at(self, y: float):
        """Channel id of the shown trace at plot height y."""
        if not self.shown:
            return None
        if self.single():
            return self.shown[0]
        row = int(round(-y / (self.spacing or 1.0)))
        return self.shown[row] if 0 <= row < len(self.shown) else None

    def _offset_of(self, channel):
        """Plot height of a shown channel's zero line (None when it is not shown)."""
        return self.offset(self.shown.index(channel)) if channel in self.shown else None

    def _scale_toggled(self, on: bool):
        self.scale.set_on(on)
        if self.spacing is not None:
            self.set_spacing(self.spacing, keep_view=True)

    def _single_range(self) -> tuple[float, float]:
        x = self.x
        if x is None or not self.shown:
            return -1.0, 1.0
        y = self.feed.sample(rows=[x.row_of(self.shown[0])])[0]   # in its file: short parts spread over it
        lo, hi = (float(v) for v in np.percentile(y, [0.01, 99.99])) if len(y) else (-1.0, 1.0)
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
    def _scene_clicked(self, ev):
        """Double-click on a row (or the single trace): rowDoubleClicked."""
        if not ev.double() or not self.shown:
            return
        if self.single():
            self.rowDoubleClicked.emit(self.shown[0])
            return
        y = self.plot.plotItem.getViewBox().mapSceneToView(ev.scenePos()).y()
        row = int(round(-y / (self.spacing or 1.0)))
        if 0 <= row < len(self.shown):
            self.rowDoubleClicked.emit(self.shown[row])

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
        show_range(self.scroll_h, *rng, *self._t_span(), self.SCALE)

    def _scroll_h(self, v):
        self.plot.setXRange(*bar_range(self.scroll_h, v, self.SCALE), padding=0)
