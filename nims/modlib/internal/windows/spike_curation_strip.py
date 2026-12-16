"""Spike Curation part: the current channel's whole recording as one long strip over the window.

The trace (the block's "signal" input) in grey with a scrollbar; wheel / arrow keys page through time, Ctrl+wheel
zooms (nims/modlib/internal/widgets/time_nav.py). Only the spikes of the units shown in the window (every unit when none
is picked in the table) are coloured, each in its unit's colour; the rest of the trace (other units, deleted
spikes) stays grey. The picked spikes are thick and dark. Spikes are drawn only inside the visible range: up to
SEGMENT_LIMIT as their waveform on the trace, more (zoomed far out) as a dot at each peak.
focus(): one picked spike moves the view to it (same zoom; from more than FOCUS_MAX_S it zooms in to FOCUS_S),
several picked spikes show the time from the first to the last.
Picking here (coloured spikes only): a click picks the nearest one (within its waveform, or CLICK_PX) — a
click on nothing clears the picked spikes —, Ctrl+drag every one in the dragged stretch (a shaded band follows
the mouse); Shift adds, a plain drag pans. Both emit spikesPicked(indices into the clusters, additive), like the
waveform / PCA views. ◀ Spike / Spike ▶ (keys ← / → in the window) ask for the previous / next spike
(stepRequested); set_step() shows where the stepping is ("12 / 230").
Missed spikes: with "+ Add spike" on, a click asks to add one there instead (addRequested(channel, sample); the
window puts it in the "Move to" unit where it matches that unit's shape). It stays on for several.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from nims.api.gui import link_time_axis, plot_theme
from nims.modlib.internal.plots.plot_helpers import ScrollPlot
from nims.modlib.internal.windows.spike_curation_views import GREY, unit_color

VIEW_S = 1.0             # first view of a recording
FOCUS_S = 0.1            # one picked spike while more than FOCUS_MAX_S is shown
FOCUS_MAX_S = 2.0
SEGMENT_LIMIT = 1500     # spikes in view drawn as waveforms; more: dots at the peaks
REFRESH_MS = 25
CLICK_PX = 8             # a click this close to a spike's peak picks it
BAND_BRUSH = (198, 40, 40, 40)
NO_SIGNAL = ("Connect the recording (the signal Spike Detection got) to the block's 'signal' input to see the "
             "channel's continuous trace here.")


class _StripViewBox(pg.ViewBox):
    """A click asks for the spike there; Ctrl+drag marks a stretch of time (a plain drag pans)."""

    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self._x0 = None
        self._band = None

    def mouseDragEvent(self, ev, axis=None):
        if ev.button() != Qt.LeftButton or (self._x0 is None and not ev.modifiers() & Qt.ControlModifier):
            super().mouseDragEvent(ev, axis)
            return
        ev.accept()
        x = self.mapSceneToView(ev.scenePos()).x()
        if ev.isStart():
            self._x0 = self.mapSceneToView(ev.buttonDownScenePos()).x()
            self._band = pg.LinearRegionItem((self._x0, x), movable=False, brush=pg.mkBrush(BAND_BRUSH),
                                             pen=pg.mkPen(None))
            self._band.setZValue(1000)
            self.addItem(self._band, ignoreBounds=True)
        if self._band is None:
            return
        self._band.setRegion((self._x0, x))
        if ev.isFinish():
            self.removeItem(self._band)
            self._band = None
            x0, self._x0 = self._x0, None
            self.owner.pick_range(min(x0, x), max(x0, x), bool(ev.modifiers() & Qt.ShiftModifier))

    def mouseClickEvent(self, ev):
        if ev.button() != Qt.LeftButton:
            super().mouseClickEvent(ev)
            return
        ev.accept()
        t = self.mapSceneToView(ev.scenePos()).x()
        if self.owner.add_mode.isChecked():
            self.owner.add_at(t)
        else:
            self.owner.pick_at(t, bool(ev.modifiers() & Qt.ShiftModifier))


class ChannelStrip(QWidget):
    spikesPicked = Signal(object, bool)   # indices into the clusters (np.ndarray), additive
    stepRequested = Signal(int)           # -1 previous / +1 next spike
    addRequested = Signal(object, int)    # channel, sample clicked with "+ Add spike" on

    def __init__(self, parent=None):
        super().__init__(parent)
        self.view = ScrollPlot(0.0, VIEW_S, VIEW_S, plot=pg.PlotWidget(viewBox=_StripViewBox(self)))
        self.plot = self.view.plot
        link_time_axis(self.plot)   # Link time (window header)
        self.plot.setLabel("left", "µV")
        self.plot.setMenuEnabled(False)
        self.vb = self.plot.plotItem.getViewBox()
        self.vb.setMouseEnabled(x=True, y=False)
        self.curve = pg.PlotDataItem(pen=pg.mkPen(GREY))
        self.curve.setDownsampling(auto=True, method="peak")
        self.curve.setClipToView(True)
        self.plot.addItem(self.curve)
        self.info = QLabel(NO_SIGNAL)
        self.info.setStyleSheet("color:#607d8b;")
        self.info.setToolTip("Click: pick a spike (on nothing: clear) · Ctrl+drag: every spike in a stretch · "
                             "Shift: add\nWheel: move in time · Ctrl+wheel: zoom · ← / →: previous / next spike")
        self.prev_b, self.next_b = QPushButton("◀ Spike"), QPushButton("Spike ▶")
        for b, step, what in ((self.prev_b, -1, "previous"), (self.next_b, 1, "next")):
            b.setToolTip(f"Pick the {what} spike of the shown units (key {'←' if step < 0 else '→'}): the trace "
                         f"follows it")
            b.clicked.connect(lambda _=False, st=step: self.stepRequested.emit(st))
        self.step_info = QLabel("")
        self.step_info.setStyleSheet("color:#37474f;")
        self.add_mode = QPushButton("+ Add spike")
        self.add_mode.setCheckable(True)
        self.add_mode.setToolTip("On: a click on a missed spike in the trace adds it to the 'Move to' unit\n"
                                 "(placed where it matches that unit's average, within ± 0.5 ms). Click again to stop.")
        self.add_mode.toggled.connect(lambda _: self.refresh())
        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.addWidget(self.info, 1)
        head.addWidget(self.add_mode)
        head.addWidget(self.prev_b)
        head.addWidget(self.step_info)
        head.addWidget(self.next_b)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(1)
        lay.addLayout(head)
        lay.addWidget(self.view, 1)
        self.x = self.c = self.ch = None
        self.row = None
        self.picked = np.zeros(0, np.int64)
        self._idx = np.zeros(0, np.int64)        # this channel's spikes (indices into c), by peak
        self._peak = np.zeros(0, np.int64)
        self._n_colors = 1
        self.colors: dict = {}                   # the user's unit colours
        self._t = None                           # time of every sample (s), per recording
        self._started = False
        self.items: list = []
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(REFRESH_MS)
        self._timer.timeout.connect(self.refresh)
        self.vb.sigXRangeChanged.connect(lambda *_: self._timer.start())

    # data -------------------------------------------------------------------------------------------
    def show_channel(self, x, c, ch, picked=None, units=None):
        """x: the recording (or None), c: the curated clusters, ch: the channel, picked: spike indices into c,
        units: the unit numbers shown (None / empty: every unit of the channel)."""
        self.picked = np.asarray(picked if picked is not None else [], np.int64)
        same_trace = x is self.x and ch == self.ch and self.row is not None
        self.x, self.c, self.ch = x, c, ch
        ref = x if x is not None else c
        self.plot.setLabel("left", ref.unit_of(ch) if ref is not None else "µV")
        if not same_trace:
            self._load_trace()
        if self.row is None:
            self._idx = self._peak = np.zeros(0, np.int64)
        else:
            m = np.flatnonzero(c.spike_channel == ch) if c is not None else np.zeros(0, np.int64)
            lab = c.labels[m] if len(m) else np.zeros(0, int)
            self._n_colors = max(int(lab.max()) + 1, 1) if len(lab) else 1   # colours as in the other views
            if units:
                m = m[np.isin(lab, list(units))]
            order = np.argsort(c.peak_index[m], kind="stable") if len(m) else m
            self._idx = m[order]
            self._peak = c.peak_index[self._idx].astype(np.int64) if len(m) else np.zeros(0, np.int64)
        self.refresh()

    def _load_trace(self):
        x, ch = self.x, self.ch
        self.row = None
        if x is None or ch is None or ch not in x.channels:
            self.curve.setData([], [])
            self.info.setText(NO_SIGNAL if x is None else f"Channel {ch} is not in the connected recording.")
            return
        self.row = x.row_of(ch)
        y = x.data[self.row]
        t0 = float(getattr(x, "t0", 0.0))
        if self._t is None or len(self._t) != len(y) or (len(y) and self._t[0] != t0):
            self._t = t0 + np.arange(len(y)) / x.fs
        if not self._started and len(y):          # the first recording: its first second; later: keep the view
            self._started = True
            self.view.set_bounds(float(self._t[0]), float(self._t[-1]))
            self.plot.setXRange(float(self._t[0]), min(float(self._t[-1]), float(self._t[0]) + VIEW_S), padding=0)
        elif len(y):
            self.view.set_bounds(float(self._t[0]), float(self._t[-1]))
        self.curve.setData(self._t, y)
        step = max(1, len(y) // 200_000)
        lo, hi = (float(v) for v in np.percentile(y[::step], [0.01, 99.99])) if len(y) else (-1.0, 1.0)
        pad = 0.1 * (hi - lo or 1.0)
        self.plot.setYRange(lo - pad, hi + pad, padding=0)

    # picking here -------------------------------------------------------------------------------------
    def spike_at(self, t: float) -> int | None:
        """The spike (index into the clusters) clicked at time t (s): the nearest peak, if the click is on its
        waveform or within CLICK_PX of it."""
        if self.row is None or not len(self._peak):
            return None
        c, fs = self.c, self.x.fs
        s = (t - float(self._t[0])) * fs
        i = int(np.searchsorted(self._peak, s))
        near = [j for j in (i - 1, i) if 0 <= j < len(self._peak)]
        j = min(near, key=lambda j: abs(self._peak[j] - s))
        a, b = self.vb.viewRange()[0]
        px = max(self.vb.width(), 1.0)
        tol = max(CLICK_PX * (b - a) / px * fs, (c.pre + c.post) / 2)
        return int(self._idx[j]) if abs(self._peak[j] - s) <= tol else None

    def pick_at(self, t: float, additive: bool = False):
        i = self.spike_at(t)
        if i is not None:
            self.spikesPicked.emit(np.array([i], np.int64), additive)
        elif not additive:
            self.spikesPicked.emit(np.zeros(0, np.int64), False)

    def add_at(self, t: float):
        """Ask to add a spike at time t (s) on the shown channel."""
        if self.row is None:
            return
        sample = int(round((t - float(self._t[0])) * self.x.fs))
        if 0 <= sample < self.x.n_samples:
            self.addRequested.emit(self.ch, sample)

    def pick_range(self, t0: float, t1: float, additive: bool = False):
        """Every spike whose peak is between t0 and t1 (s)."""
        if self.row is None:
            return
        s0, s1 = ((t - float(self._t[0])) * self.x.fs for t in (t0, t1))
        i0, i1 = int(np.searchsorted(self._peak, s0)), int(np.searchsorted(self._peak, s1, side="right"))
        if i1 > i0:
            self.spikesPicked.emit(self._idx[i0:i1].copy(), additive)

    # moving to picked spikes ------------------------------------------------------------------------------
    def focus(self, spikes):
        """Show the picked spikes: one at the centre (same zoom), several from the first to the last."""
        x, c = self.x, self.c
        if self.row is None or c is None:
            return
        spikes = np.asarray(spikes, np.int64)
        spikes = spikes[(spikes < c.n_spikes)]
        spikes = spikes[c.spike_channel[spikes] == self.ch]
        if not len(spikes):
            return
        t = self._t[0] + c.peak_index[spikes] / x.fs
        lo, hi = float(t.min()), float(t.max())
        a, b = self.vb.viewRange()[0]
        if hi - lo < 1e-9:
            span = b - a if b - a <= FOCUS_MAX_S else FOCUS_S
            self.plot.setXRange(lo - span / 2, lo + span / 2, padding=0)
        else:
            pad = max(0.05 * (hi - lo), (c.pre + c.post) / x.fs)
            self.plot.setXRange(lo - pad, hi + pad, padding=0)
        self.refresh()

    # drawing ------------------------------------------------------------------------------------------
    def refresh(self):
        self._timer.stop()
        for it in self.items:
            self.plot.removeItem(it)
        self.items = []
        x, c = self.x, self.c
        if self.row is None or c is None:
            return
        a, b = self.vb.viewRange()[0]
        t0, fs, y = float(self._t[0]), x.fs, x.data[self.row]
        i0 = int(np.searchsorted(self._peak, (a - t0) * fs - c.post))
        i1 = int(np.searchsorted(self._peak, (b - t0) * fs + c.pre, side="right"))
        idx, peaks = self._idx[i0:i1], self._peak[i0:i1]
        n_colors = self._n_colors
        labels = c.labels[idx].astype(int)
        picked = np.isin(idx, self.picked)
        width = c.pre + c.post                     # 0: spike times only (e.g. units read from a file): dots
        waves = len(idx) <= SEGMENT_LIMIT and width > 0
        groups = [(pg.mkPen(unit_color(int(k), n_colors, colors=self.colors), width=1.5), (labels == k) & ~picked, 6)
                  for k in np.unique(labels)]
        groups.append((pg.mkPen(plot_theme.DARK, width=2.4), picked, 7))
        for pen, m, z in groups:
            if not m.any():
                continue
            if waves:
                item = self._segments(peaks[m], c.pre, c.pre + c.post, y, t0, fs, pen)
            else:
                pk = np.clip(peaks[m], 0, len(y) - 1)
                item = pg.ScatterPlotItem(t0 + pk / fs, y[pk], size=7 if z == 7 else 4, pen=None,
                                          brush=pg.mkBrush(pen.color()))
            item.setZValue(z)
            self.plot.addItem(item, ignoreBounds=True)
            self.items.append(item)
        n_picked = int(picked.sum())
        shown = f"{len(idx)} spike{'s' if len(idx) != 1 else ''} in view" + (f", {n_picked} picked" if n_picked else "")
        how = "" if waves or not len(idx) else " (dots at the spike times)" if not width else             " (dots at the peaks: zoom in for the waveforms)"
        todo = ("click a missed spike to add it ('+ Add spike' is on)" if self.add_mode.isChecked() else
                "click: pick (on nothing: clear), Ctrl+drag: a stretch, Shift: add")
        self.info.setText(f"Channel {self.ch} · {a:.3f}–{b:.3f} s · {shown}{how} — {todo} · wheel: move, "
                          f"Ctrl+wheel: zoom")

    def set_step(self, text: str):
        self.step_info.setText(text)

    def view_samples(self) -> tuple[float, float]:
        """The visible stretch in samples of the recording."""
        a, b = self.vb.viewRange()[0]
        t0 = float(self._t[0]) if self._t is not None and len(self._t) else 0.0
        fs = self.x.fs if self.x is not None else 1.0
        return (a - t0) * fs, (b - t0) * fs

    @staticmethod
    def _segments(peaks, pre: int, width: int, y, t0: float, fs: float, pen):
        """The trace under each spike as one NaN-separated line."""
        ii = (peaks - pre)[:, None] + np.arange(width)[None, :]
        ok = (ii >= 0) & (ii < len(y))
        ii = np.clip(ii, 0, len(y) - 1)
        ys = np.where(ok, y[ii], np.nan)
        xs = t0 + ii / fs
        nan = np.full((len(peaks), 1), np.nan)
        return pg.PlotCurveItem(np.hstack([xs, nan]).ravel(), np.hstack([ys, nan]).ravel(), pen=pen,
                                connect="finite")
