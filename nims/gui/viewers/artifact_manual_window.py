"""Window of the "Artifact rejection (manual)" block: scroll through the input and mark artifacts.

Stacked multichannel traces (legacy "All Channels" view) of the block INPUT. Only the visible time
window is drawn, peak-decimated (min/max per pixel), so long high-rate recordings stay fluid.

Marking
  * Shift+drag (or drag in Mark mode, key M) on the traces  -> new bad interval (red)
  * drag a red region / its edges                          -> move / resize it
  * right-click a region (or select it and press Delete)   -> delete it
  * click a channel label on the left axis, or tick the channel list -> bad channel (greyed)
  * marks already on the input (e.g. from an automatic artifact block) are amber; "Import" copies
    them into this block so they can be edited (useful with Upstream marks = replace)

Keys: ←/→ scroll ¼ window (Shift: full), PgUp/PgDn full window, Home/End, ↑/↓ one channel,
+/− channel spacing, M mark mode, N/P next/previous mark, Delete remove the selected interval.

Every edit is written to the block params (text, see nims/viewers/artifact_manual.py) as soon as a
drag ends, so the live system recomputes everything downstream. Programmatic API (tests, scripts):
add_interval, remove_interval, set_channel_bad, toggle_channel, import_upstream, clear_marks,
own_intervals, own_bad_channels, jump_to, set_window, next_mark, prev_mark.
"""
from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QFont
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QMenu, QPushButton, QSplitter, QToolButton, QVBoxLayout, QWidget)

from nims.data import SignalData
from nims.data.annotations import merge_intervals
from nims.viewers.artifact_manual import (BLOCK_NAME, format_channels, format_intervals, parse_channels,
                                          parse_intervals, resolve_channels)

from ..scopes.plot_helpers import channel_color
from ..scopes.traces import SPACING_STEP, auto_spacing
from .base import ViewerWindow
from .registry import register_window

OWN_BRUSH = (229, 57, 53, 80)
OWN_HOVER = (229, 57, 53, 100)
OWN_SELECTED = (255, 82, 82, 130)
OWN_LINE = (229, 57, 53, 220)
UP_BRUSH = (255, 170, 0, 50)
UP_LINE = (255, 170, 0, 160)
BAD_PEN = (110, 110, 110)
UP_BAD_PEN = (150, 120, 80)
UP_COLOR = "#e69500"
DEFAULT_WINDOW = 10.0   # s
MARGIN = 0.25           # draw this fraction of the window beyond each side (smooth small pans)
MAX_REGION_ITEMS = 400  # region items kept around the view at once


def _key(iv) -> tuple[float, float]:
    return (float(iv[0]), float(iv[1]))


def _same(a, b, tol: float = 1e-6) -> bool:
    return abs(a[0] - b[0]) <= tol and abs(a[1] - b[1]) <= tol


class _MarkViewBox(pg.ViewBox):
    """ViewBox where Shift+drag (or any left drag in Mark mode) draws a new bad interval."""

    def __init__(self, owner):
        super().__init__()
        self._owner = owner

    def mouseDragEvent(self, ev, axis=None):
        o = self._owner
        shift = bool(ev.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if axis is None and ev.button() == Qt.MouseButton.LeftButton and (o.mark_mode or shift):
            ev.accept()
            x0 = self.mapSceneToView(ev.buttonDownScenePos()).x()
            x1 = self.mapSceneToView(ev.scenePos()).x()
            o._drag_mark(x0, x1, ev.isStart(), ev.isFinish())
            return
        super().mouseDragEvent(ev, axis)


class _ChannelAxis(pg.AxisItem):
    """Left axis with channel labels; clicking a label toggles that channel bad."""

    def __init__(self, owner):
        super().__init__("left")
        self._owner = owner
        self.setToolTip("Click a channel label to mark / unmark it as bad")

    def mouseClickEvent(self, ev):
        lv = self.linkedView()
        if lv is not None and ev.button() == Qt.MouseButton.LeftButton:
            y = lv.mapSceneToView(ev.scenePos()).y()
            if self._owner._click_channel_y(y):
                ev.accept()
                return
        super().mouseClickEvent(ev)


class _Region(pg.LinearRegionItem):
    """One interval: own (editable, red) or upstream (read-only, amber)."""

    def __init__(self, owner, key, own: bool, bounds):
        brush = OWN_BRUSH if own else UP_BRUSH
        super().__init__(values=key, brush=pg.mkBrush(brush), pen=pg.mkPen(OWN_LINE if own else UP_LINE),
                         hoverBrush=pg.mkBrush(OWN_HOVER if own else brush),
                         hoverPen=pg.mkPen((255, 255, 255), width=2) if own else None,
                         movable=own, bounds=bounds)
        self._owner = owner
        self.key = key
        self.own = own
        self.setZValue(-10 if own else -20)
        if own:
            self.sigRegionChangeFinished.connect(lambda item: owner._region_finished(item))

    def set_selected(self, on: bool):
        self.setBrush(pg.mkBrush(OWN_SELECTED if on else (OWN_BRUSH if self.own else UP_BRUSH)))

    def mouseClickEvent(self, ev):
        if self.moving:
            return super().mouseClickEvent(ev)
        if ev.button() == Qt.MouseButton.LeftButton:
            ev.accept()
            self._owner.select_interval(self.key, jump=False)
        elif ev.button() == Qt.MouseButton.RightButton:
            ev.accept()
            self._owner._region_menu(self, ev.screenPos())


class ArtifactManualWindow(ViewerWindow):
    wants_inputs = True
    wants_outputs = False  # the output is only the input + our params; nothing to show

    # UI ---------------------------------------------------------------------------------
    def build(self, body: QWidget):
        self.sig: SignalData | None = None
        self._own: list[list[float]] = []       # parsed from params.intervals
        self._own_ch: list = []                 # parsed from params.bad_channels
        self._up_iv: list[list[float]] = []     # marks already on the input
        self._up_ch: list = []
        self._param_error = ""
        self.spacing = 500.0
        self.mark_mode = False
        self._selected: tuple[float, float] | None = None
        self._own_items: dict[tuple, _Region] = {}
        self._up_items: dict[tuple, _Region] = {}
        self._curves: list[pg.PlotCurveItem] = []
        self._drag_item: pg.LinearRegionItem | None = None

        self.vb = _MarkViewBox(self)
        self.axis = _ChannelAxis(self)
        self.plot = pg.PlotWidget(viewBox=self.vb, axisItems={"left": self.axis})
        self.plot.setLabel("bottom", "Time", units="s")
        self.plot.showGrid(x=True, y=False, alpha=0.15)
        self.plot.setMenuEnabled(False)
        self.vb.sigXRangeChanged.connect(self._x_changed)
        self.vb.sigYRangeChanged.connect(lambda *_: self._schedule_redraw())
        self.plot.installEventFilter(self)
        self.plot.viewport().installEventFilter(self)

        self.hscroll = pg.QtWidgets.QScrollBar(Qt.Horizontal)
        self.hscroll.valueChanged.connect(self._scrolled)

        self._redraw_timer = QTimer(self)
        self._redraw_timer.setSingleShot(True)
        self._redraw_timer.setInterval(15)
        self._redraw_timer.timeout.connect(self._redraw)
        self._regions_timer = QTimer(self)  # rebuild region items outside of their own signal handlers
        self._regions_timer.setSingleShot(True)
        self._regions_timer.setInterval(0)
        self._regions_timer.timeout.connect(self._refresh_regions)

        # controls
        self.win_spin = QDoubleSpinBox()
        self.win_spin.setRange(0.01, 1e6)
        self.win_spin.setDecimals(2)
        self.win_spin.setValue(DEFAULT_WINDOW)
        self.win_spin.setSuffix(" s")
        self.win_spin.setToolTip("Length of the visible time window")
        self.win_spin.valueChanged.connect(self.set_window)
        self.spacing_spin = QDoubleSpinBox()
        self.spacing_spin.setRange(1, 1e7)
        self.spacing_spin.setDecimals(0)
        self.spacing_spin.setSingleStep(SPACING_STEP)
        self.spacing_spin.setSuffix(" µV")
        self.spacing_spin.setToolTip("Channel spacing (+ / − keys)")
        self.spacing_spin.valueChanged.connect(self.set_spacing)
        self.mark_btn = QToolButton()
        self.mark_btn.setText("Mark mode (M)")
        self.mark_btn.setCheckable(True)
        self.mark_btn.setToolTip("Drag on the traces to mark a bad interval (otherwise Shift+drag)")
        self.mark_btn.toggled.connect(self.set_mark_mode)
        prev_btn = QPushButton("◀ Prev mark (P)")
        prev_btn.clicked.connect(self.prev_mark)
        next_btn = QPushButton("Next mark (N) ▶")
        next_btn.clicked.connect(self.next_mark)
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("add to upstream marks", "add")
        self.mode_combo.addItem("replace upstream marks", "replace")
        self.mode_combo.setToolTip("Marks already on the input (amber): keep them (add) or drop them (replace)")
        self.mode_combo.currentIndexChanged.connect(self._mode_changed)
        self.import_btn = QPushButton("Import upstream")
        self.import_btn.setToolTip("Copy the amber marks of the input into this block (editable)")
        self.import_btn.clicked.connect(self.import_upstream)

        top = QHBoxLayout()
        top.setContentsMargins(4, 2, 4, 2)
        for w in (QLabel("Window"), self.win_spin, QLabel("Spacing"), self.spacing_spin, self.mark_btn,
                  prev_btn, next_btn):
            top.addWidget(w)
        top.addStretch()
        top.addWidget(QLabel("Upstream:"))
        top.addWidget(self.mode_combo)
        top.addWidget(self.import_btn)
        hint = QLabel("Shift+drag = new bad interval · drag edges to adjust · right-click = delete · "
                      "click a channel label = bad channel · ←/→ PgUp/PgDn scroll · N/P next/prev mark")
        hint.setStyleSheet("color:#78909c;")

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(2)
        ll.addLayout(top)
        ll.addWidget(hint)
        ll.addWidget(self.plot, 1)
        ll.addWidget(self.hscroll)

        # side panel
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.iv_list = QListWidget()
        self.iv_list.itemClicked.connect(self._iv_clicked)
        self.iv_list.itemActivated.connect(self._iv_clicked)
        del_btn = QPushButton("Delete")
        del_btn.clicked.connect(self.delete_selected)
        clear_btn = QPushButton("Clear all")
        clear_btn.setToolTip("Remove every mark of this block (upstream marks stay)")
        clear_btn.clicked.connect(self.clear_marks)
        self.ch_list = QListWidget()
        self.ch_list.itemChanged.connect(self._ch_item_changed)
        self.ch_list.itemClicked.connect(self._ch_clicked)

        side = QWidget()
        side.setMinimumWidth(250)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(4, 2, 4, 2)
        sl.addWidget(self.summary)
        sl.addWidget(QLabel("<b>Bad intervals</b> (click to jump)"))
        sl.addWidget(self.iv_list, 3)
        row = QHBoxLayout()
        row.addWidget(del_btn)
        row.addWidget(clear_btn)
        sl.addLayout(row)
        sl.addWidget(QLabel("<b>Channels</b> (checked = bad)"))
        sl.addWidget(self.ch_list, 2)

        split = QSplitter(Qt.Horizontal)
        split.addWidget(left)
        split.addWidget(side)
        split.setStretchFactor(0, 1)
        split.setSizes([820, 280])
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(split)
        self.setFocusPolicy(Qt.StrongFocus)
        self._sync_mode_combo()

    # data -------------------------------------------------------------------------------
    def on_data(self, result: dict):
        x = (result.get("inputs") or {}).get("in")
        if x is None:
            self.status("connect a continuous signal to the input")
            return
        if not isinstance(x, SignalData):
            self.status(f"expects continuous data, got {type(x).__name__}", error=True)
            return
        old = self.sig
        self.sig = x
        same = (old is not None and old.data is x.data and old.fs == x.fs and old.t0 == x.t0
                and list(old.channels) == list(x.channels))
        if not same:
            self._set_signal(old)
        up_iv, up_ch = merge_intervals(x.bad_intervals), list(x.bad_channels)
        if up_iv != self._up_iv or up_ch != self._up_ch or not same:
            self._up_iv, self._up_ch = up_iv, up_ch
            for item in list(self._up_items.values()):
                self.vb.removeItem(item)
            self._up_items.clear()
            self._marks_changed(channels=True)
        self.sync_from_params()

    def _set_signal(self, old: SignalData | None):
        """New input values: rebuild curves if the channels changed, keep the user's view."""
        x = self.sig
        if old is None or list(old.channels) != list(x.channels):
            for c in self._curves:
                self.vb.removeItem(c)
            self._curves = []
            n = x.n_channels
            for i in range(n):
                c = pg.PlotCurveItem(pen=pg.mkPen(channel_color(i, n)), skipFiniteCheck=True)
                self.vb.addItem(c)
                self._curves.append(c)
            self._fill_channel_list()
        if old is None:
            self.spacing = auto_spacing(np.asarray(x.data[:, : int(min(x.n_samples, 60 * x.fs))]))
            self.spacing_spin.blockSignals(True)
            self.spacing_spin.setValue(self.spacing)
            self.spacing_spin.blockSignals(False)
        t0, t1 = self._extent()
        self.vb.setLimits(xMin=t0, xMax=t1)
        self._apply_spacing(reset_y=old is None or old.n_channels != x.n_channels)
        a, b = self.vb.viewRange()[0]
        if old is None or b <= t0 or a >= t1:
            span = min(DEFAULT_WINDOW, t1 - t0) if t1 > t0 else 1.0
            self.vb.setXRange(t0, t0 + span, padding=0)
        for item in list(self._own_items.values()):
            item.setBounds([t0, t1])
        self._schedule_redraw()

    def _extent(self) -> tuple[float, float]:
        x = self.sig
        if x is None or not x.n_samples:
            return 0.0, 1.0
        return float(x.t0), float(x.t0 + x.n_samples / x.fs)

    # params <-> marks ---------------------------------------------------------------------
    def sync_from_params(self):
        """Show the marks stored in the block params (they may also be edited elsewhere)."""
        p = self.params
        errors = []
        try:
            own = parse_intervals(p.intervals)
        except ValueError as e:
            own, errors = self._own, errors + [str(e)]
        try:
            own_ch = parse_channels(p.bad_channels)
        except ValueError as e:
            own_ch, errors = self._own_ch, errors + [str(e)]
        self._param_error = "; ".join(errors)
        iv_changed = own != self._own
        ch_changed = own_ch != self._own_ch
        self._own, self._own_ch = own, own_ch
        self._sync_mode_combo()
        if iv_changed or ch_changed:
            self._marks_changed(channels=ch_changed)
        else:
            self._update_summary()

    def _write(self, intervals=None, channels=None):
        """Store marks in the block params (-> live recompute downstream) and show them."""
        changes = {}
        if intervals is not None:
            text = format_intervals(intervals)
            self._own = parse_intervals(text)  # canonical (merged, rounded) form
            changes["intervals"] = text
        if channels is not None:
            chans = list(dict.fromkeys(channels))
            text = format_channels(chans)
            self._own_ch = parse_channels(text)
            changes["bad_channels"] = text
        self._param_error = ""
        if changes:
            self.set_params(**changes)
        self._marks_changed(channels=channels is not None)

    def _marks_changed(self, channels: bool = False):
        self._fill_interval_list()
        if channels:
            self._update_channel_styles()
        self._regions_timer.start()
        self._update_summary()

    def _mode_changed(self, _i):
        mode = self.mode_combo.currentData()
        if mode and mode != self.params.mode:
            self.set_params(mode=mode)
        self._update_summary()

    def _sync_mode_combo(self):
        i = self.mode_combo.findData(self.params.mode)
        if i >= 0 and i != self.mode_combo.currentIndex():
            self.mode_combo.blockSignals(True)
            self.mode_combo.setCurrentIndex(i)
            self.mode_combo.blockSignals(False)

    # public API (GUI + scripts) ---------------------------------------------------------------
    def own_intervals(self) -> list[list[float]]:
        return [list(iv) for iv in self._own]

    def own_bad_channels(self) -> list:
        return list(self._own_ch)

    def upstream_intervals(self) -> list[list[float]]:
        return [list(iv) for iv in self._up_iv]

    def upstream_bad_channels(self) -> list:
        return list(self._up_ch)

    def add_interval(self, a: float, b: float):
        a, b = sorted((float(a), float(b)))
        t0, t1 = self._extent() if self.sig is not None else (a, b)
        a, b = max(a, t0), min(b, t1)
        if b > a:
            self._write(intervals=self._own + [[a, b]])
            self._select_containing(a, b)

    def _select_containing(self, a: float, b: float):
        """Select the (possibly merged) own interval that now holds [a, b]."""
        iv = next((iv for iv in self._own if iv[0] <= a + 1e-4 and iv[1] >= b - 1e-4), None)
        if iv is not None:
            self.select_interval(iv, jump=False)

    def remove_interval(self, a: float, b: float | None = None):
        """Remove the own interval equal to [a, b] (or containing time `a` when b is None)."""
        if b is None:
            keep = [iv for iv in self._own if not (iv[0] <= a <= iv[1])]
        else:
            keep = [iv for iv in self._own if not _same(iv, (a, b), 1e-3)]
        if len(keep) != len(self._own):
            if self._selected is not None and not any(_same(iv, self._selected) for iv in keep):
                self._selected = None
            self._write(intervals=keep)

    def clear_marks(self):
        self._selected = None
        self._write(intervals=[], channels=[])

    def set_channel_bad(self, channel_id, bad: bool = True):
        found, _ = resolve_channels([channel_id], list(self.sig.channels) if self.sig is not None else [channel_id])
        cid = found[0] if found else channel_id
        current = [c for c in self._own_ch if str(c) != str(cid)]
        self._write(channels=current + [cid] if bad else current)

    def toggle_channel(self, channel_id):
        self.set_channel_bad(channel_id, not self._is_own_bad(channel_id))

    def import_upstream(self):
        """Copy the input's marks into this block's params (editable from now on)."""
        self._write(intervals=self._own + self._up_iv,
                    channels=list(self._own_ch) + [c for c in self._up_ch if not self._is_own_bad(c)])

    def delete_selected(self):
        if self._selected is not None:
            self.remove_interval(*self._selected)

    def select_interval(self, key, jump: bool = True):
        self._selected = _key(key)
        if jump:
            self.jump_to((key[0] + key[1]) / 2)
        for k, item in self._own_items.items():
            item.set_selected(_same(k, self._selected))
        self.iv_list.blockSignals(True)
        for i in range(self.iv_list.count()):
            it = self.iv_list.item(i)
            if _same(it.data(Qt.UserRole)[1:], self._selected):
                self.iv_list.setCurrentRow(i)
                break
        self.iv_list.blockSignals(False)

    def jump_to(self, t: float):
        """Center the view on time t (keeps the window length)."""
        a, b = self.vb.viewRange()[0]
        span = b - a
        t0, t1 = self._extent()
        start = min(max(t - span / 2, t0), max(t0, t1 - span))
        self.vb.setXRange(start, start + span, padding=0)

    def set_window(self, seconds: float):
        a, _ = self.vb.viewRange()[0]
        t0, t1 = self._extent()
        span = min(float(seconds), t1 - t0) if t1 > t0 else float(seconds)
        a = min(a, t1 - span)
        self.vb.setXRange(a, a + span, padding=0)

    def scroll_by(self, fraction: float):
        a, b = self.vb.viewRange()[0]
        span = b - a
        t0, t1 = self._extent()
        start = min(max(a + fraction * span, t0), max(t0, t1 - span))
        self.vb.setXRange(start, start + span, padding=0)

    def _all_marks(self) -> list[tuple[float, float]]:
        return sorted({_key(iv) for iv in self._own + self._up_iv})

    def next_mark(self):
        a, b = self.vb.viewRange()[0]
        c = (a + b) / 2
        eps = (b - a) * 1e-3
        for iv in self._all_marks():
            if (iv[0] + iv[1]) / 2 > c + eps:
                return self.select_interval(iv)
        self.status("no next mark")

    def prev_mark(self):
        a, b = self.vb.viewRange()[0]
        c = (a + b) / 2
        eps = (b - a) * 1e-3
        for iv in reversed(self._all_marks()):
            if (iv[0] + iv[1]) / 2 < c - eps:
                return self.select_interval(iv)
        self.status("no previous mark")

    def set_mark_mode(self, on: bool):
        self.mark_mode = bool(on)
        if self.mark_btn.isChecked() != self.mark_mode:
            self.mark_btn.setChecked(self.mark_mode)
        self.plot.setCursor(Qt.CrossCursor if self.mark_mode else Qt.ArrowCursor)

    def set_spacing(self, value: float):
        if value > 0:
            self.spacing = float(value)
            self._apply_spacing(reset_y=False)

    def on_channel(self, channel_id):
        if self.sig is None or channel_id not in list(self.sig.channels):
            return
        y = -self.spacing * list(self.sig.channels).index(channel_id)
        lo, hi = self.vb.viewRange()[1]
        if not (lo <= y <= hi):
            h = hi - lo
            self.vb.setYRange(y - h / 2, y + h / 2, padding=0)

    # interactions --------------------------------------------------------------------------
    def _drag_mark(self, x0: float, x1: float, start: bool, finish: bool):
        t0, t1 = self._extent()
        a, b = sorted((min(max(x0, t0), t1), min(max(x1, t0), t1)))
        if self._drag_item is None:
            self._drag_item = pg.LinearRegionItem(values=(a, b), brush=pg.mkBrush(OWN_SELECTED), movable=False)
            self._drag_item.setZValue(-5)
            self.vb.addItem(self._drag_item)
        self._drag_item.setRegion((a, b))
        if finish:
            self.vb.removeItem(self._drag_item)
            self._drag_item = None
            px = self.vb.viewPixelSize()[0]
            if b - a >= 3 * px:
                self.add_interval(a, b)

    def _region_finished(self, item: _Region):
        a, b = item.getRegion()
        if _same((a, b), item.key):
            return
        others = [iv for iv in self._own if not _same(iv, item.key)]
        self._write(intervals=others + [[a, b]])
        self._select_containing(a, b)

    def _region_menu(self, item: _Region, screen_pos):
        menu = QMenu(self)
        a, b = item.key
        if item.own:
            menu.addAction(f"Delete interval {a:.3f}–{b:.3f} s", lambda: self.remove_interval(a, b))
        else:
            menu.addAction("Import this upstream interval",
                           lambda: self._write(intervals=self._own + [[a, b]]))
        pos = screen_pos.toPoint() if hasattr(screen_pos, "toPoint") else screen_pos
        menu.exec(pos)

    def _click_channel_y(self, y: float) -> bool:
        if self.sig is None or not self.sig.n_channels:
            return False
        row = int(round(-y / self.spacing))
        if 0 <= row < self.sig.n_channels:
            cid = self.sig.channels[row]
            self.toggle_channel(cid)
            self.select_channel(cid)
            return True
        return False

    def _iv_clicked(self, item: QListWidgetItem):
        kind, a, b = item.data(Qt.UserRole)
        self.select_interval((a, b), jump=True)

    def _ch_item_changed(self, item: QListWidgetItem):
        cid = item.data(Qt.UserRole)
        bad = item.checkState() == Qt.Checked
        if bad != self._is_own_bad(cid):
            self.set_channel_bad(cid, bad)

    def _ch_clicked(self, item: QListWidgetItem):
        self.on_channel(item.data(Qt.UserRole))
        self.select_channel(item.data(Qt.UserRole))

    # keyboard -------------------------------------------------------------------------------
    def _handle_key(self, e) -> bool:
        k = e.key()
        shift = bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if k == Qt.Key_Right:
            self.scroll_by(1.0 if shift else 0.25)
        elif k == Qt.Key_Left:
            self.scroll_by(-1.0 if shift else -0.25)
        elif k == Qt.Key_PageDown:
            self.scroll_by(1.0)
        elif k == Qt.Key_PageUp:
            self.scroll_by(-1.0)
        elif k == Qt.Key_Home:
            self.scroll_by(-1e12)
        elif k == Qt.Key_End:
            self.scroll_by(1e12)
        elif k in (Qt.Key_Up, Qt.Key_Down):
            d = self.spacing if k == Qt.Key_Up else -self.spacing
            lo, hi = self.vb.viewRange()[1]
            self.vb.setYRange(lo + d, hi + d, padding=0)
        elif k in (Qt.Key_Plus, Qt.Key_Equal):
            self.spacing_spin.setValue(self.spacing + SPACING_STEP)
        elif k == Qt.Key_Minus:
            if self.spacing > SPACING_STEP:
                self.spacing_spin.setValue(self.spacing - SPACING_STEP)
        elif k == Qt.Key_M:
            self.set_mark_mode(not self.mark_mode)
        elif k == Qt.Key_N:
            self.next_mark()
        elif k == Qt.Key_P:
            self.prev_mark()
        elif k in (Qt.Key_Delete, Qt.Key_Backspace):
            self.delete_selected()
        elif k == Qt.Key_Escape and self.mark_mode:
            self.set_mark_mode(False)
        else:
            return False
        return True

    def eventFilter(self, obj, e):
        if e.type() == e.Type.KeyPress and self._handle_key(e):
            return True
        return super().eventFilter(obj, e)

    def keyPressEvent(self, e):
        if not self._handle_key(e):
            super().keyPressEvent(e)

    # drawing ---------------------------------------------------------------------------------
    def _apply_spacing(self, reset_y: bool):
        if self.sig is None:
            return
        n = self.sig.n_channels
        s = self.spacing
        self.vb.setLimits(yMin=-(n + 2) * s, yMax=3 * s)
        if reset_y:
            self.vb.setYRange(-(n - 1) * s - s, s, padding=0)
        if self.spacing_spin.value() != s:
            self.spacing_spin.blockSignals(True)
            self.spacing_spin.setValue(s)
            self.spacing_spin.blockSignals(False)
        self._update_ticks()
        self._schedule_redraw()

    def _update_ticks(self):
        if self.sig is None:
            return
        ticks = []
        for i, c in enumerate(self.sig.channels):
            mark = "✕ " if self._is_own_bad(c) else ("(✕) " if self._is_up_bad(c) else "")
            ticks.append((-self.spacing * i, mark + self.sig.channel_label(i)))
        self.axis.setTicks([ticks])

    def _schedule_redraw(self):
        self._redraw_timer.start()

    def _x_changed(self, _vb, rng):
        a, b = rng
        span = b - a
        t0, t1 = self._extent()
        scale = 1000.0
        self.hscroll.blockSignals(True)
        self.hscroll.setPageStep(max(1, int(span * scale)))
        self.hscroll.setSingleStep(max(1, int(span * scale / 4)))
        self.hscroll.setRange(int(t0 * scale), int(max(t0, t1 - span) * scale))
        self.hscroll.setValue(int(a * scale))
        self.hscroll.blockSignals(False)
        if abs(self.win_spin.value() - span) > 1e-3 * max(span, 1e-9):
            self.win_spin.blockSignals(True)
            self.win_spin.setValue(span)
            self.win_spin.blockSignals(False)
        self._schedule_redraw()

    def _scrolled(self, value):
        a = value / 1000.0
        span = self.hscroll.pageStep() / 1000.0
        self.vb.setXRange(a, a + span, padding=0)

    def _redraw(self):
        """Draw only the visible window (+ margin), min/max decimated to about one pair per pixel."""
        x = self.sig
        if x is None or not x.n_samples or not self._curves:
            return
        (a, b), (ylo, yhi) = self.vb.viewRange()
        span = b - a
        i0 = max(0, int(math.floor((a - MARGIN * span - x.t0) * x.fs)))
        i1 = min(x.n_samples, int(math.ceil((b + MARGIN * span - x.t0) * x.fs)) + 1)
        n = x.n_channels
        s = self.spacing
        rows = [r for r in range(n) if ylo - 2 * s <= -s * r <= yhi + 2 * s]
        for r, c in enumerate(self._curves):
            if r not in rows:
                c.setData([], [])
        if i1 - i0 < 2 or not rows:
            self._refresh_regions()
            return
        bins = max(200, int(self.vb.width() or 1000)) * (1 + 2 * MARGIN)
        step = int((i1 - i0) // bins)
        r0, r1 = rows[0], rows[-1] + 1
        block = x.data[r0:r1, i0:i1]
        if step >= 2:
            k = (i1 - i0) // step
            seg = np.asarray(block[:, : k * step]).reshape(r1 - r0, k, step)
            y = np.empty((r1 - r0, 2 * k), np.float32)
            y[:, 0::2] = seg.min(axis=2)
            y[:, 1::2] = seg.max(axis=2)
            t = x.t0 + (i0 + np.repeat(np.arange(k) * step, 2) + np.tile([0, step - 1], k)) / x.fs
        else:
            y = np.asarray(block, dtype=np.float32)
            t = x.t0 + np.arange(i0, i1) / x.fs
        for r in rows:
            c = self._curves[r]
            c.setData(t, y[r - r0])
            c.setPos(0, -s * r)
        self._update_channel_pens()
        self._refresh_regions()

    def _update_channel_pens(self):
        if self.sig is None:
            return
        n = self.sig.n_channels
        for i, (cid, c) in enumerate(zip(self.sig.channels, self._curves)):
            if self._is_own_bad(cid):
                pen = pg.mkPen(BAD_PEN, style=Qt.DotLine)
            elif self._is_up_bad(cid) and self.params.mode == "add":
                pen = pg.mkPen(UP_BAD_PEN, style=Qt.DotLine)
            else:
                pen = pg.mkPen(channel_color(i, n))
            c.setPen(pen)

    def _refresh_regions(self):
        """Keep region items for the intervals around the view (own: editable, upstream: amber)."""
        if self.sig is None:
            return
        a, b = self.vb.viewRange()[0]
        span = b - a
        lo, hi = a - span, b + span
        bounds = list(self._extent())
        for store, intervals, own in ((self._own_items, self._own, True), (self._up_items, self._up_iv, False)):
            want = [_key(iv) for iv in intervals if iv[1] >= lo and iv[0] <= hi][:MAX_REGION_ITEMS]
            wanted = set(want)
            for k in list(store):
                item = store[k]
                if k not in wanted and not item.moving and not any(ln.moving for ln in item.lines):
                    self.vb.removeItem(item)
                    del store[k]
            for k in want:
                if k not in store:
                    item = _Region(self, k, own, bounds)
                    self.vb.addItem(item)
                    store[k] = item
            if own:
                for k, item in store.items():
                    item.set_selected(self._selected is not None and _same(k, self._selected))

    # side panel -------------------------------------------------------------------------------
    def _fill_interval_list(self):
        self.iv_list.blockSignals(True)
        self.iv_list.clear()
        rows = [("own", *iv) for iv in self._own] + [("up", *iv) for iv in self._up_iv]
        rows.sort(key=lambda r: r[1])
        for kind, a, b in rows[:5000]:
            text = f"{a:.3f} – {b:.3f} s  ({b - a:.3f})"
            it = QListWidgetItem(("↑ " if kind == "up" else "") + text)
            it.setData(Qt.UserRole, (kind, a, b))
            if kind == "up":
                it.setForeground(QBrush(QColor(UP_COLOR)))
                it.setToolTip("Mark already on the input (upstream); right-click it in the plot to import")
            self.iv_list.addItem(it)
            if self._selected is not None and _same((a, b), self._selected):
                self.iv_list.setCurrentItem(it)
        self.iv_list.blockSignals(False)

    def _fill_channel_list(self):
        self.ch_list.blockSignals(True)
        self.ch_list.clear()
        if self.sig is not None:
            for i, cid in enumerate(self.sig.channels):
                it = QListWidgetItem(self.sig.channel_label(i))
                it.setData(Qt.UserRole, cid)
                it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                it.setCheckState(Qt.Unchecked)
                self.ch_list.addItem(it)
        self.ch_list.blockSignals(False)
        self._update_channel_styles()

    def _update_channel_styles(self):
        if self.sig is None:
            return
        self.ch_list.blockSignals(True)
        for i in range(self.ch_list.count()):
            it = self.ch_list.item(i)
            cid = it.data(Qt.UserRole)
            it.setCheckState(Qt.Checked if self._is_own_bad(cid) else Qt.Unchecked)
            up = self._is_up_bad(cid)
            label = self.sig.channel_label(i) + ("   ↑ upstream bad" if up else "")
            if it.text() != label:
                it.setText(label)
            f = QFont(it.font())
            f.setItalic(up)
            it.setFont(f)
            it.setForeground(QBrush(QColor(UP_COLOR)) if up else QBrush())
        self.ch_list.blockSignals(False)
        self._update_ticks()
        self._update_channel_pens()

    def _update_summary(self):
        own_t = sum(b - a for a, b in self._own)
        t0, t1 = self._extent()
        dur = max(t1 - t0, 1e-12)
        parts = [f"<b>This block</b>: {len(self._own)} interval(s), {own_t:.2f} s ({100 * own_t / dur:.1f} %)"
                 f"<br>{len(self._own_ch)} bad channel(s)"]
        if self._up_iv or self._up_ch:
            up_t = sum(b - a for a, b in self._up_iv)
            verb = "kept" if self.params.mode == "add" else "dropped"
            parts.append(f"<span style='color:{UP_COLOR}'><b>Upstream</b> ({verb}): {len(self._up_iv)} interval(s), "
                         f"{up_t:.2f} s<br>{len(self._up_ch)} bad channel(s)</span>")
        if self._param_error:
            parts.append(f"<span style='color:#e53935'>Params: {self._param_error}</span>")
        self.summary.setText("<br>".join(parts))
        self.import_btn.setEnabled(bool(self._up_iv or self._up_ch))

    # helpers ---------------------------------------------------------------------------------
    def _is_own_bad(self, cid) -> bool:
        return any(c == cid or str(c) == str(cid) for c in self._own_ch)

    def _is_up_bad(self, cid) -> bool:
        return any(c == cid or str(c) == str(cid) for c in self._up_ch)


register_window(BLOCK_NAME)(ArtifactManualWindow)
