"""Signal view "All Channels" tab: stacked traces, or one channel in detail (double-click switches).

Stacked (legacy nPlotWidget):
  * channel i drawn at -spacing × i; + / - keys step the spacing (fine below 1000 µV, coarse above; legacy adjustChan2Chan)
  * horizontal / vertical scrollbars synced with the view (nPlotWidget.xRangeChanged / yRangeChanged)
  * a clickable band per channel that selects and highlights it (ChannelRegionItem + channelSelected)
  * the left axis names the channels; a µV scale in every row (lines at ±a, ±2a with numbers on the right
    axis, faint lines between; nims/modlib/internal/widgets/stack_scale.py) — "µV scale" switches it off
One channel (double-click a row; double-click again to go back): that channel alone, large, with a µV axis;
Shift+wheel zooms the amplitude and ↑ / ↓ show the previous / next channel.
Both: spike marks over the spikes (coloured by cluster for ClusterData; nims/modlib/internal/widgets/spike_marks.py), bad
intervals shaded, bad channels greyed; wheel / keys page through time (nims/modlib/internal/widgets/time_nav.py);
Measure (C) / Ctrl+click reads sample values (nims/modlib/internal/widgets/measure.py).

Speed: the view range is set before curves get their data, curves are only refilled when the signal changes,
and a hidden channel keeps its data but skips all work (nims/modlib/internal/widgets/lazy_curve.py), so switching between
all channels and one channel is a visibility switch. New data (upstream parameter change) keeps zoom, scroll, spacing and selection.

A recording still in its file (FileArray, large recordings) is never read whole: the curves get what is around
the view, read ahead in the background, with a coarse overview of the whole recording built at low priority
(nims/modlib/internal/widgets/file_traces.py). A signal in memory is drawn exactly as before.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QScrollBar, QVBoxLayout, QWidget

from nims.api import ClusterData, LazyArray, SignalData, SpikeData
from nims.api.gui import link_time_axis, plot_theme
from nims.modlib.internal.plots.plot_helpers import controls_row, fast_plot
from nims.modlib.internal.widgets.auto_spacing import auto_spacing
from nims.modlib.internal.widgets.file_traces import FileTraceFeeder
from nims.modlib.internal.widgets.lazy_curve import LazyCurve
from nims.modlib.internal.widgets.measure import MeasureTool
from nims.modlib.internal.widgets.scrollbars import bar_range, show_range
from nims.modlib.internal.widgets.spacing_spin import SpacingSpinBox, next_spacing
from nims.modlib.internal.widgets.spike_marks import SpikeMarks
from nims.modlib.internal.widgets.stack_scale import StackScale
from nims.modlib.internal.widgets.time_nav import TimeNav

LEGACY_VIEW_S = 10.0                       # nPlotWidget initial x range
BAND_BRUSH = QColor(0, 0, 0, 1)            # ChannelRegionItem.unselect
BAND_SELECTED = QColor(128, 128, 128, 50)  # ChannelRegionItem.select / hover
BAND_BAD = plot_theme.bad_channel_brush()  # bad channel: hatched band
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


class StackedTraces(QWidget):
    channelClicked = Signal(int)   # data row
    singleChanged = Signal(object)  # data row shown alone, or None (stacked)
    SCALE = 1000

    def __init__(self, parent=None):
        super().__init__(parent)
        self.data: SignalData | None = None
        self.t = np.zeros(0)
        self.spacing: float | None = None
        self.selected_row: int | None = None
        self.single_row: int | None = None   # one channel in detail
        self.curves: list[LazyCurve] = []
        self._filled: set = set()             # rows whose curve holds the current signal's data
        self.bands: list[ChannelBand] = []
        self.bad_regions: list[pg.LinearRegionItem] = []
        self._stacked_y = None                # y range to go back to after the single view
        self.y_min, self.y_max = -1.0, 1.0
        self.feeder: FileTraceFeeder | None = None   # a recording still in its file: draws around the view
        self._points = None                   # its last (t, y), for curves shown later (one channel -> all)

        self.plot = pg.PlotWidget()
        fast_plot(self.plot)
        self.plot.disableAutoRange()          # ranges are set explicitly (auto range re-scans every sample)
        self.plot.setLabel("bottom", "Time", units="s")
        link_time_axis(self.plot)   # Link time (window header)
        self.marks = SpikeMarks(self.plot)
        self.scale = StackScale(self.plot)
        self.plot.scene().sigMouseClicked.connect(self._scene_clicked)
        self.spin = SpacingSpinBox()
        self.spin.valueChanged.connect(self.set_spacing)
        self.spin_label = QLabel("Channel spacing")
        self.scale_box = QCheckBox("µV scale")
        self.scale_box.setChecked(True)
        self.scale_box.setToolTip("Reference lines in every channel's row, with µV numbers on the right")
        self.scale_box.toggled.connect(self._scale_toggled)
        self.hint = QLabel("( + / − spacing · click a channel to select it · double-click: that channel alone )")
        self.hint.setStyleSheet("color:#78909c;")
        self.info = QLabel()
        self.info.setStyleSheet("color:#607d8b;")
        self.file_info = QLabel()             # a recording still in its file: how far the overview is
        self.file_info.setStyleSheet("color:#607d8b;")
        self.measure = MeasureTool(self.plot, signal=lambda: self.data, row_at=self._row_at,
                                   offset_of=self._offset_of)

        self.scroll_h = QScrollBar(Qt.Horizontal)
        self.scroll_v = QScrollBar(Qt.Vertical)
        self.scroll_v.setInvertedAppearance(True)
        self.scroll_h.valueChanged.connect(self._scroll_h)
        self.scroll_v.valueChanged.connect(self._scroll_v)
        self.plot.plotItem.sigXRangeChanged.connect(self._x_changed)
        self.plot.plotItem.sigYRangeChanged.connect(self._y_changed)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.addLayout(controls_row(self.spin_label, self.spin, self.scale_box, self.measure.button, self.hint,
                                   self.info, self.file_info))
        row = QHBoxLayout()
        row.addWidget(self.plot)
        row.addWidget(self.scroll_v)
        lay.addLayout(row)
        lay.addWidget(self.scroll_h)
        self.setFocusPolicy(Qt.StrongFocus)
        self.plot.installEventFilter(self)
        self.nav = TimeNav(self.plot, y_step=lambda: self.spacing or 1.0)

    # data ---------------------------------------------------------------------------
    def set_data(self, x: SignalData, spikes: SpikeData | None = None):
        """Show `x` (and optional spikes). Keeps zoom / scroll / spacing / selection when replacing data."""
        first = self.data is None
        view = None if first else self.plot.viewRange()
        new_signal = x is not self.data
        self.data = x
        if new_signal:
            self._stop_feeder()
            if isinstance(x.data, LazyArray):   # never x.time(): it alone may be hundreds of MB
                self.t = np.array([x.t0, x.t0 + max(0, x.n_samples - 1) / x.fs]) if x.n_samples else np.zeros(0)
                self.feeder = FileTraceFeeder(x, self._deliver, on_progress=self._file_progress)
                stop = self.feeder.stop_event
                self.destroyed.connect(lambda *_: stop.set())   # window closed: stop reading
            else:
                self.t = x.time()
            self._filled = set()
            self._points = None
        n = x.n_channels
        if self.spacing is None:
            self.spacing = auto_spacing(x.data)
        if self.single_row is not None and self.single_row >= n:
            self.single_row = None
        bad = set(x.bad_channels)
        t0, t1 = self._t_span()
        # the view first: curves filled afterwards are downsampled for the visible window only
        if first:
            xa, xb = t0, min(t1, t0 + LEGACY_VIEW_S)
        else:
            xa, xb = max(t0, view[0][0]), min(t1, view[0][1])
            if xb <= xa:
                xa, xb = t0, min(t1, t0 + LEGACY_VIEW_S)
        self.plot.setLimits(xMin=t0, xMax=t1)
        self.plot.setXRange(xa, xb, padding=0)
        while len(self.curves) < n:
            c = LazyCurve()
            self.plot.addItem(c, ignoreBounds=True)   # bounds of every sample are never needed
            self.curves.append(c)
        for i in range(n, len(self.curves)):
            self.curves[i].hide_curve()
        while len(self.bands) > n:
            self.plot.removeItem(self.bands.pop())
        for i in range(n):
            if i >= len(self.bands):
                band = ChannelBand(i)
                band.sigClicked.connect(self._band_clicked)
                self.plot.addItem(band)
                self.bands.append(band)
            self.bands[i].set_state(selected=(i == self.selected_row), bad=x.channels[i] in bad)
        if self.selected_row is not None and self.selected_row >= n:
            self.selected_row = None
        self._fill_curves()

        for r in self.bad_regions:
            self.plot.removeItem(r)
        self.bad_regions = []
        for a, b in x.bad_intervals:
            r = plot_theme.artifact_region(a, b)
            r.setZValue(-20)
            self.plot.addItem(r, ignoreBounds=True)
            self.bad_regions.append(r)

        self._draw_spikes(spikes)
        extra = []
        if spikes is not None:
            extra.append(f"{len(self.marks)} spikes" + (" (coloured by cluster)" if isinstance(spikes, ClusterData) else ""))
        if x.bad_intervals:
            extra.append(f"{len(x.bad_intervals)} bad intervals")
        if bad:
            extra.append(f"bad ch: {', '.join(map(str, x.bad_channels))}")
        self.info.setText("   ".join(extra))

        self._file_progress()
        self.set_spacing(self.spacing)
        if first:
            self.plot.setYRange(-(n - 0.5) * self.spacing, 0.5 * self.spacing, padding=0.02)
        elif self.single_row is not None:
            self._single_y()
        else:
            self.plot.setYRange(*view[1], padding=0)
        self._feed_view()

    # measuring (nims/modlib/internal/widgets/measure.py) ----------------------------------------
    def _row_at(self, y: float):
        """Channel id of the trace at plot height y."""
        x = self.data
        if x is None or not x.n_channels:
            return None
        if self.single_row is not None:
            return x.channels[self.single_row]
        row = int(round(-y / (self.spacing or 1.0)))
        return x.channels[row] if 0 <= row < x.n_channels else None

    def _offset_of(self, channel):
        """Plot height of a channel's zero line (None when it is not drawn)."""
        x = self.data
        if x is None or channel not in list(x.channels):
            return None
        row = x.row_of(channel)
        if self.single_row is not None:
            return 0.0 if row == self.single_row else None
        return -(self.spacing or 1.0) * row

    def _fill_curves(self):
        """Show the rows of the current mode (all, or the single row). Hidden rows keep their data and
        skip all work; a row gets new data only when the signal changed."""
        x = self.data
        bad = set(x.bad_channels)
        n = x.n_channels
        for i in range(n):
            c = self.curves[i]
            if self.single_row is not None and i != self.single_row:
                c.hide_curve()
                continue
            if i not in self._filled:
                c.setPen(BAD_PEN if x.channels[i] in bad else pg.mkPen(plot_theme.channel_color(i, n)))
                c.setVisible(True)
                if self.feeder is None:
                    c.setData(self.t, x.data[i])
                    self._filled.add(i)
                elif self._points is not None:   # in its file: what the feeder gave last
                    c.setData(self._points[0], self._points[1][i], connect="finite")
                    self._filled.add(i)
            else:
                c.show_curve()

    # a recording still in its file (nims/modlib/internal/widgets/file_traces.py) ----------------------------
    def _stop_feeder(self):
        if self.feeder is not None:
            self.feeder.stop()
            self.feeder = None

    def _feed_view(self):
        if self.feeder is not None:
            (xa, xb), _ = self.plot.viewRange()
            self.feeder.view_changed(xa, xb, int(self.plot.plotItem.getViewBox().width()))

    def _deliver(self, t, y):
        """New points around the view: every shown curve gets them; hidden ones when they are shown."""
        self._points = (t, y)
        self._filled = set()
        for i in range(min(self.data.n_channels, y.shape[0], len(self.curves))):   # curves made later get it then
            if self.single_row is None or i == self.single_row:
                self.curves[i].setData(t, y[i], connect="finite")
                self._filled.add(i)

    def _file_progress(self):
        if self.feeder is None:
            self.file_info.setText("")
            return
        p = self.feeder.progress()
        self.file_info.setText("in the file · overview " + ("ready" if p >= 1 else f"{p:.0%}"))
        self.file_info.setToolTip("The recording stays in its file: what is around the view is read as you move. "
                                  "A coarse picture of the whole recording is built in the background at low "
                                  "priority; a part it has not reached yet stays blank until it is read.")

    def _t_span(self):
        return (float(self.t[0]), float(self.t[-1])) if len(self.t) > 1 else (0.0, 1.0)

    def _draw_spikes(self, spikes):
        x = self.data
        if spikes is None or spikes.n_spikes == 0:
            self.marks.clear()
            return
        index = {c: i for i, c in enumerate(x.channels)}
        ids, inverse = np.unique(spikes.spike_channel, return_inverse=True)
        rows = np.array([index.get(c, -1) for c in ids.tolist()], dtype=int)[inverse]
        keep = rows >= 0
        if self.single_row is not None:
            keep &= rows == self.single_row
        labels = spikes.labels[keep] if isinstance(spikes, ClusterData) and len(spikes.labels) == spikes.n_spikes \
            else None
        self._spikes = spikes
        self.marks.set_spikes(spikes.peak_times[keep] - spikes.pre / spikes.fs, (spikes.pre + spikes.post) / spikes.fs,
                              rows[keep], labels)

    def _mark_geometry(self, rows):
        if self.single_row is not None:
            lo, hi = self._data_range(self.single_row)
            return np.full(len(rows), lo), np.full(len(rows), hi - lo)
        s = self.spacing or 1.0
        return -s * rows - s / 2, np.full(len(rows), s)

    def _data_range(self, row: int) -> tuple[float, float]:
        d = self.data.data
        if isinstance(d, LazyArray):   # short parts spread over the recording, not all of it
            y = d.sample(total=200_000, rows=[row])[0]
        else:
            y = d[row]
            y = y[::max(1, len(y) // 200_000)]
        lo, hi = (float(v) for v in np.percentile(y, [0.01, 99.99])) if len(y) else (-1.0, 1.0)
        pad = 0.1 * (hi - lo or 1.0)
        return lo - pad, hi + pad

    # spacing (legacy adjustChan2Chan) -------------------------------------------------
    def set_spacing(self, value: float):
        if self.data is None:
            return
        self.spacing = s = float(value)
        x = self.data
        n = x.n_channels
        single = self.single_row is not None
        for i, c in enumerate(self.curves[:n]):
            c.setPos(0, 0.0 if single else -s * i)   # move the curve instead of recomputing its data
        for i, b in enumerate(self.bands):
            b.setRegion([-s * i - s / 2, -s * i + s / 2])
            b.setVisible(not single)
        self.marks.set_geometry(self._mark_geometry)
        ax = self.plot.getAxis("left")
        bad = set(x.bad_channels)
        t0, t1 = self._t_span()
        if single:
            ax.setTicks(None)
            ax.setLabel(f"{x.channel_label(self.single_row)} (µV)")
            lo, hi = self._data_range(self.single_row)
            pad = 2 * (hi - lo)
            self.y_min, self.y_max = lo - pad, hi + pad
        else:
            ax.setLabel("")
            ax.setTicks([[(-s * i, x.channel_label(i) + (" (bad)" if x.channels[i] in bad else ""))
                          for i in range(n)]])
            self.y_min, self.y_max = (-n - 2) * s, s * 3
        self.plot.setLimits(xMin=t0, xMax=t1, yMin=self.y_min, yMax=self.y_max)
        self.scale.update([-s * i for i in range(n)], s, t0, t1, visible=not single)
        for w in (self.spin, self.spin_label, self.scroll_v, self.scale_box):
            w.setVisible(not single)
        self.nav.y_step = None if single else (lambda: self.spacing or 1.0)   # single: Shift+wheel zooms µV
        self.nav.on_channel = self._step_single if single else None
        self.hint.setText("( double-click: back to all channels · ↑ ↓: previous / next channel )" if single else
                          "( + / − spacing · click a channel to select it · double-click: that channel alone )")
        if self.spin.value() != s:
            self.spin.blockSignals(True)
            self.spin.setValue(s)
            self.spin.blockSignals(False)
        self.measure.refresh()

    def _scale_toggled(self, on: bool):
        self.scale.set_on(on)
        if self.spacing is not None:
            self.set_spacing(self.spacing)

    def _spacing_key(self, e) -> bool:
        if e.key() not in (Qt.Key_Plus, Qt.Key_Equal, Qt.Key_Minus) or self.spacing is None \
                or self.single_row is not None:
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

    # one channel in detail ----------------------------------------------------------------
    def set_single(self, row: int | None):
        """Show data row `row` alone (None: all channels again)."""
        if self.data is None or row == self.single_row:
            return
        if row is not None and not 0 <= row < self.data.n_channels:
            return
        if self.single_row is None:
            self._stacked_y = self.plot.viewRange()[1]
        self.single_row = row
        self._fill_curves()
        self.set_spacing(self.spacing)
        if getattr(self, "_spikes", None) is not None:
            self._draw_spikes(self._spikes)
        if row is None:
            if self._stacked_y is not None:
                self.plot.setYRange(*self._stacked_y, padding=0)
        else:
            self._single_y()
            self.set_selected(row)
        self.singleChanged.emit(row)

    def _single_y(self):
        self.plot.setYRange(*self._data_range(self.single_row), padding=0)

    def _step_single(self, step: int):
        if self.single_row is not None:
            row = min(max(self.single_row + step, 0), self.data.n_channels - 1)
            if row != self.single_row:
                self.set_single(row)
                self.channelClicked.emit(row)

    def _scene_clicked(self, ev):
        if not ev.double() or self.data is None:
            return
        if self.single_row is not None:
            self.set_single(None)
            return
        y = self.plot.plotItem.getViewBox().mapSceneToView(ev.scenePos()).y()
        row = int(round(-y / (self.spacing or 1.0)))
        if 0 <= row < self.data.n_channels:
            self.set_single(row)
            self.channelClicked.emit(row)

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
        show_range(self.scroll_h, *rng, *self._t_span(), self.SCALE)
        self._feed_view()

    def _y_changed(self, _vb, rng):
        show_range(self.scroll_v, *rng, self.y_min, self.y_max)

    def _scroll_h(self, v):
        self.plot.setXRange(*bar_range(self.scroll_h, v, self.SCALE), padding=0)

    def _scroll_v(self, v):
        self.plot.setYRange(*bar_range(self.scroll_v, v), padding=0)
