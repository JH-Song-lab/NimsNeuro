"""Window of the "Artifact rejection" block: scroll through the input and mark artifacts by hand and / or
let the automatic detection mark them.

Stacked multichannel traces (legacy "All Channels" view) of the block INPUT, drawn like the Signal view
(nims/modlib/internal/widgets/lazy_curve.py): only the visible time window, peak-decimated (min/max per pixel),
coarser while the view moves, and only the rows near the view, so long high-rate recordings stay fluid.
Double-click a row: that channel alone, large, with a µV axis (↑/↓ previous / next channel, Shift+wheel
amplitude zoom); double-click again: all channels. Measure (C) / Ctrl+click reads sample values
(nims/modlib/internal/widgets/measure.py).

Marking
  * Shift+drag (or drag in Mark mode, key M) on the traces  -> new bad interval (red)
  * drag a red region / its edges                          -> move / resize it
  * right-click a region (or select it and press Delete)   -> delete it
  * click a channel label on the left axis, or tick the channel list -> bad channel (greyed)
  * marks already on the input (from an earlier block) are amber; "Import" copies them into this
    block so they can be edited (useful with Upstream marks = replace)

Automatic detection (side panel): tick it and set the detectors; what it finds is purple (read-only,
from the block's output). "Copy to my marks" turns the purple marks into hand marks (then editable:
move, resize, delete) and switches the detection off.

Keys: ←/→ scroll ¼ window (Shift: full), PgUp/PgDn full window, Home/End, ↑/↓ one channel,
wheel = time, Shift+wheel = channels, Ctrl+wheel = time zoom (nims/modlib/internal/widgets/time_nav.py),
+/− channel spacing, M mark mode, N/P next/previous mark, Delete remove the selected interval.

Every edit is written to the block params (text, see nims/modules/processor/preprocess/artifact_rejection.py) as soon as a
drag ends, so the live system recomputes everything downstream. Programmatic API (tests, scripts):
add_interval, remove_interval, set_channel_bad, toggle_channel, import_upstream, clear_marks,
copy_auto_marks, set_auto, own_intervals, own_bad_channels, auto_intervals, auto_bad_channels,
jump_to, set_window, next_mark, prev_mark.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QFont
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QListWidget,
                               QListWidgetItem, QMenu, QPushButton, QSplitter, QToolButton, QVBoxLayout, QWidget)

from nims.api import LazyArray, SignalData, describe_params, merge_intervals
from nims.api.gui import (ViewerWindow, channel_color, editor_value_equals, link_time_axis, make_editor,
                          on_editor_change, plot_theme, read_editor, register_window, set_editor)
from nims.modlib.internal.widgets.auto_spacing import auto_spacing
from nims.modlib.internal.widgets.lazy_curve import LazyCurve
from nims.modlib.internal.widgets.measure import MeasureTool
from nims.modlib.internal.widgets.trace_feed import TraceFeed
from nims.modlib.internal.widgets.spacing_spin import SpacingSpinBox, next_spacing
from nims.modlib.internal.widgets.time_nav import TimeNav
from nims.modules.processor.preprocess.artifact_rejection import (AUTO_FIELDS, BLOCK_NAME, format_channels,
                                                                  format_intervals, parse_channels,
                                                                  parse_intervals, resolve_channels)

OWN_BRUSH = plot_theme.ARTIFACT_FILL
OWN_HOVER = (229, 57, 53, 130)
OWN_SELECTED = (229, 57, 53, 160)
OWN_LINE = plot_theme.ARTIFACT_EDGE
UP_BRUSH = plot_theme.UPSTREAM_FILL
UP_LINE = plot_theme.UPSTREAM_EDGE
BAD_PEN = (110, 110, 110)
UP_BAD_PEN = (150, 120, 80)
UP_COLOR = "#e69500"
AUTO_BRUSH = (126, 87, 194, 80)    # automatic marks: purple, read-only
AUTO_LINE = (94, 53, 177, 220)
AUTO_BAD_PEN = (126, 87, 194)
AUTO_COLOR = "#5e35b1"
DEFAULT_WINDOW = 10.0   # s
MAX_REGION_ITEMS = 400  # region items kept around the view at once
HINT_STACKED = ("Shift+drag = new bad interval · drag edges to adjust · right-click = delete · "
                "click a channel label = bad channel · double-click = that channel alone · wheel / ←→ = time · "
                "Shift+wheel / ↑↓ = channels · Ctrl+wheel = zoom · N/P next/prev mark · C / Ctrl+click = measure")
HINT_SINGLE = ("one channel: double-click = back to all channels · ↑↓ = previous / next channel · "
               "Shift+wheel = amplitude zoom · Shift+drag = new bad interval · C / Ctrl+click = measure")


def _key(iv) -> tuple[float, float]:
    return (float(iv[0]), float(iv[1]))


def _same(a, b, tol: float = 1e-6) -> bool:
    return abs(a[0] - b[0]) <= tol and abs(a[1] - b[1]) <= tol


def subtract_intervals(intervals, minus, min_len: float = 1e-6) -> list[list[float]]:
    """Parts of the (merged) intervals not covered by any of `minus`."""
    cut = merge_intervals(minus)
    out = []
    for a, b in merge_intervals(intervals):
        pieces = [[a, b]]
        for c, d in cut:
            if d <= a or c >= b:
                continue
            nxt = []
            for x, y in pieces:
                if x < c:
                    nxt.append([x, min(y, c)])
                if y > d:
                    nxt.append([max(x, d), y])
            pieces = nxt
        out.extend(iv for iv in pieces if iv[1] - iv[0] > min_len)
    return out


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
    """One interval: own (editable, red), upstream (read-only, amber) or automatic (read-only, purple)."""

    STYLE = {"own": (OWN_BRUSH, OWN_LINE, -10), "up": (UP_BRUSH, UP_LINE, -20), "auto": (AUTO_BRUSH, AUTO_LINE, -15)}

    def __init__(self, owner, key, kind: str, bounds):
        brush, line, z = self.STYLE[kind]
        own = kind == "own"
        super().__init__(values=key, brush=pg.mkBrush(brush), pen=pg.mkPen(line),
                         hoverBrush=pg.mkBrush(OWN_HOVER if own else brush),
                         hoverPen=pg.mkPen((183, 28, 28), width=2) if own else None,
                         movable=own, bounds=bounds)
        self._owner = owner
        self.key = key
        self.kind = kind
        self.own = own
        self.setZValue(z)
        if own:
            self.sigRegionChangeFinished.connect(lambda item: owner._region_finished(item))

    def set_selected(self, on: bool):
        self.setBrush(pg.mkBrush(OWN_SELECTED if on else self.STYLE[self.kind][0]))

    def mouseClickEvent(self, ev):
        if self.moving:
            return super().mouseClickEvent(ev)
        if ev.button() == Qt.MouseButton.LeftButton:
            ev.accept()
            self._owner.select_interval(self.key, jump=False)
        elif ev.button() == Qt.MouseButton.RightButton:
            ev.accept()
            self._owner._region_menu(self, ev.screenPos())


class ArtifactRejectionWindow(ViewerWindow):
    shows_plot = True
    wants_inputs = True
    accepts_lazy = True   # a recording still in its file: the traces read what is around the view
    wants_outputs = True  # the automatic marks are read from the output

    # UI ---------------------------------------------------------------------------------
    def build(self, body: QWidget):
        self.sig: SignalData | None = None
        self._own: list[list[float]] = []       # parsed from params.intervals
        self._own_ch: list = []                 # parsed from params.bad_channels
        self._up_iv: list[list[float]] = []     # marks already on the input
        self._up_ch: list = []
        self._auto_iv: list[list[float]] = []   # found by the automatic detection (from the output)
        self._auto_ch: list = []
        self._param_error = ""
        self.spacing = 500.0
        self.mark_mode = False
        self._selected: tuple[float, float] | None = None
        self._own_items: dict[tuple, _Region] = {}
        self._up_items: dict[tuple, _Region] = {}
        self._auto_items: dict[tuple, _Region] = {}
        self._curves: list[LazyCurve] = []
        self._pen_keys: list = []               # pen of each curve (set again only when it changes)
        self._t = np.zeros(0)
        self.single_row: int | None = None      # one channel in detail (double-click)
        self._stacked_y = None                  # y range to go back to after the single view
        self._drag_item: pg.LinearRegionItem | None = None

        self.vb = _MarkViewBox(self)
        self.axis = _ChannelAxis(self)
        self.plot = pg.PlotWidget(viewBox=self.vb, axisItems={"left": self.axis})
        self.plot.setLabel("bottom", "Time", units="s")
        link_time_axis(self.plot)   # Link time (window header)
        self.plot.showGrid(x=True, y=False, alpha=0.15)
        self.plot.setMenuEnabled(False)
        self.vb.sigXRangeChanged.connect(self._x_changed)
        # the curves' samples: from memory, or around the view for a recording still in its file
        self.feed = TraceFeed(self.vb)
        self.vb.sigYRangeChanged.connect(lambda *_: self._schedule_redraw())
        self.plot.installEventFilter(self)
        self.plot.viewport().installEventFilter(self)
        self.plot.scene().sigMouseClicked.connect(self._scene_clicked)
        self.nav = TimeNav(self.plot, y_step=lambda: self.spacing, keys=False)   # wheel (keys: _handle_key)
        self.measure = MeasureTool(self.plot, signal=lambda: self.sig, row_at=self._row_at, offset_of=self._offset_of)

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
        self.spacing_spin = SpacingSpinBox()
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

        self.spacing_label = QLabel("Spacing")
        top = QHBoxLayout()
        top.setContentsMargins(4, 2, 4, 2)
        for w in (QLabel("Window"), self.win_spin, self.spacing_label, self.spacing_spin, self.mark_btn,
                  prev_btn, next_btn, self.measure.button):
            top.addWidget(w)
        top.addStretch()
        top.addWidget(QLabel("Upstream:"))
        top.addWidget(self.mode_combo)
        top.addWidget(self.import_btn)
        self.hint = QLabel(HINT_STACKED)
        self.hint.setStyleSheet("color:#78909c;")

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(2)
        ll.addLayout(top)
        ll.addWidget(self.hint)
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
        sl.addWidget(self._build_auto_panel())

        split = QSplitter(Qt.Horizontal)
        split.addWidget(left)
        split.addWidget(side)
        split.setStretchFactor(0, 1)
        split.setSizes([800, 320])
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(split)
        self.setFocusPolicy(Qt.StrongFocus)
        self._sync_mode_combo()

    def _build_auto_panel(self) -> QGroupBox:
        """Automatic detection: on/off and the detector settings (only those that apply are shown)."""
        box = QGroupBox("Automatic detection")
        self._auto_form = QFormLayout(box)
        self._auto_form.setContentsMargins(6, 4, 6, 4)
        self._auto_fields = [f for f in describe_params(type(self.params)) if f.name in AUTO_FIELDS]
        self._auto_controls: dict[str, QWidget] = {}
        self._auto_syncing = False
        for f in self._auto_fields:
            w = make_editor(f, getattr(self.params, f.name), compact=True)
            on_editor_change(w, lambda n=f.name: None, lambda n=f.name: self._auto_edited(n))
            if f.help:
                w.setToolTip(f.help)
            self._auto_form.addRow("Detect automatically" if f.name == "auto" else f.label.strip(), w)
            self._auto_controls[f.name] = w
        self.copy_auto_btn = QPushButton("Copy to my marks (editable)")
        self.copy_auto_btn.setToolTip("Turn the purple automatic marks into this block's own marks (red, editable) "
                                      "and switch the automatic detection off")
        self.copy_auto_btn.clicked.connect(self.copy_auto_marks)
        self._auto_form.addRow(self.copy_auto_btn)
        self._sync_auto_panel()
        return box

    def _auto_edited(self, name: str):
        if self._auto_syncing:
            return
        f = next(f for f in self._auto_fields if f.name == name)
        try:
            value = read_editor(f, self._auto_controls[name])
        except (TypeError, ValueError):
            return
        if value != getattr(self.params, name):
            self.set_params(**{name: value})
        self._sync_auto_panel()

    def show_params(self):
        self.sync_from_params()

    def _sync_auto_panel(self):
        """Show the detector settings of the params; rows that do not apply are hidden."""
        self._auto_syncing = True
        try:
            for f in self._auto_fields:
                w = self._auto_controls[f.name]
                value = getattr(self.params, f.name)
                if not editor_value_equals(f, w, value):
                    set_editor(w, value)
                self._auto_form.setRowVisible(w, f.shown(self.params))
            self._auto_form.setRowVisible(self.copy_auto_btn, bool(self.params.auto))
            self.copy_auto_btn.setEnabled(bool(self._auto_iv or self._auto_ch))
        finally:
            self._auto_syncing = False

    def set_auto(self, on: bool = True, **settings):
        """Switch the automatic detection on / off, optionally with detector settings (tests / scripts)."""
        self.set_params(auto=bool(on), **settings)
        self._sync_auto_panel()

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
        self._take_auto_marks((result.get("outputs") or {}).get("out"))

    def _take_auto_marks(self, y):
        """What the automatic detection added: the output's marks minus the hand / upstream marks."""
        if not self.params.auto or not isinstance(y, SignalData):
            auto_iv, auto_ch = [], []
        else:
            kept_up_iv = self._up_iv if self.params.mode == "add" else []
            kept_up_ch = self._up_ch if self.params.mode == "add" else []
            auto_iv = subtract_intervals(y.bad_intervals, self._own + kept_up_iv)
            known = [str(c) for c in list(self._own_ch) + list(kept_up_ch)]
            auto_ch = [c for c in y.bad_channels if str(c) not in known]
        changed = auto_iv != self._auto_iv or auto_ch != self._auto_ch
        self._auto_iv, self._auto_ch = auto_iv, auto_ch
        if changed:
            for item in list(self._auto_items.values()):
                self.vb.removeItem(item)
            self._auto_items.clear()
            self._marks_changed(channels=True)
        self._sync_auto_panel()

    def _set_signal(self, old: SignalData | None):
        """New input values: rebuild curves if the channels changed, keep the user's view."""
        x = self.sig
        if old is None or list(old.channels) != list(x.channels):
            for c in self._curves:
                self.vb.removeItem(c)
            self._curves = [LazyCurve() for _ in range(x.n_channels)]
            self._pen_keys = [None] * x.n_channels
            for c in self._curves:
                self.vb.addItem(c, ignoreBounds=True)   # bounds of every sample are never needed
            if self.single_row is not None and self.single_row >= x.n_channels:
                self.single_row = None
            self._fill_channel_list()
        if old is None:
            first = x.data if isinstance(x.data, LazyArray) else x.data[:, : int(min(x.n_samples, 60 * x.fs))]
            self.spacing = auto_spacing(first)   # in its file: short parts spread over it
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
        # the view first: the curves get the data afterwards and are downsampled for the visible window only
        self.feed.set_signal(x)
        self._t = self.feed.t
        for item in list(self._own_items.values()):
            item.setBounds([t0, t1])
        self._redraw()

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
        if hasattr(self, "_auto_controls"):
            self._sync_auto_panel()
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

    def auto_intervals(self) -> list[list[float]]:
        return [list(iv) for iv in self._auto_iv]

    def auto_bad_channels(self) -> list:
        return list(self._auto_ch)

    def copy_auto_marks(self):
        """Make the automatic marks this block's own (editable) marks and switch the detection off."""
        intervals = self._own + self._auto_iv
        channels = list(self._own_ch) + [c for c in self._auto_ch if not self._is_own_bad(c)]
        self.set_params(auto=False)
        self._auto_iv, self._auto_ch = [], []
        for item in list(self._auto_items.values()):
            self.vb.removeItem(item)
        self._auto_items.clear()
        self._write(intervals=intervals, channels=channels)
        self._sync_auto_panel()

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
        return sorted({_key(iv) for iv in self._own + self._up_iv + self._auto_iv})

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
        if self.single_row is not None:
            self.set_single(list(self.sig.channels).index(channel_id))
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
        elif item.kind == "auto":
            menu.addAction("Copy this automatic interval to my marks",
                           lambda: self._write(intervals=self._own + [[a, b]]))
            menu.addAction("Copy all automatic marks (and switch detection off)", self.copy_auto_marks)
        else:
            menu.addAction("Import this upstream interval",
                           lambda: self._write(intervals=self._own + [[a, b]]))
        pos = screen_pos.toPoint() if hasattr(screen_pos, "toPoint") else screen_pos
        menu.exec(pos)

    def _click_channel_y(self, y: float) -> bool:
        if self.sig is None or not self.sig.n_channels or self.single_row is not None:
            return False   # one channel: the axis is in µV (use the channel list)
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
        elif k in (Qt.Key_Up, Qt.Key_Down) and self.single_row is not None:
            row = self.single_row + (-1 if k == Qt.Key_Up else 1)
            if self.sig is not None and 0 <= row < self.sig.n_channels:
                self.set_single(row)
        elif k in (Qt.Key_Up, Qt.Key_Down):
            d = self.spacing if k == Qt.Key_Up else -self.spacing
            lo, hi = self.vb.viewRange()[1]
            self.vb.setYRange(lo + d, hi + d, padding=0)
        elif k in (Qt.Key_Plus, Qt.Key_Equal, Qt.Key_Minus) and self.single_row is not None:
            pass   # no channel spacing with one channel (Shift+wheel zooms the amplitude)
        elif k in (Qt.Key_Plus, Qt.Key_Equal):
            self.spacing_spin.setValue(next_spacing(self.spacing, True))
        elif k == Qt.Key_Minus:
            self.spacing_spin.setValue(next_spacing(self.spacing, False))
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
        single = self.single_row is not None
        if single:
            lo, hi = self._data_range(self.single_row)
            pad = 2 * (hi - lo)
            self.vb.setLimits(yMin=lo - pad, yMax=hi + pad)
        else:
            self.vb.setLimits(yMin=-(n + 2) * s, yMax=3 * s)
            if reset_y:
                self.vb.setYRange(-(n - 1) * s - s, s, padding=0)
        self.spacing_spin.set_unit(self.sig.common_unit())
        if self.spacing_spin.value() != s:
            self.spacing_spin.blockSignals(True)
            self.spacing_spin.setValue(s)
            self.spacing_spin.blockSignals(False)
        for w in (self.spacing_label, self.spacing_spin):
            w.setVisible(not single)
        self.nav.y_step = None if single else (lambda: self.spacing)   # single: Shift+wheel zooms µV
        self.hint.setText(HINT_SINGLE if single else HINT_STACKED)
        self._update_ticks()
        self._redraw()
        self.measure.refresh()

    def _update_ticks(self):
        if self.sig is None:
            return
        if self.single_row is not None:
            self.axis.setTicks(None)
            self.axis.setLabel(f"{self.sig.channel_label(self.single_row)} "
                               f"({self.sig.unit_of(self.sig.channels[self.single_row])})")
            return
        self.axis.setLabel("")
        ticks = []
        for i, c in enumerate(self.sig.channels):
            mark = "✕ " if self._is_own_bad(c) else ("(✕) " if self._is_up_bad(c) or self._is_auto_bad(c) else "")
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
        """Show the rows near the view (a hidden curve skips all work; nims/modlib/internal/widgets/lazy_curve.py
        clips and downsamples the visible ones on every pan / zoom) and the interval items around it."""
        x = self.sig
        if x is None or not x.n_samples or not self._curves:
            return
        s = self.spacing
        if self.single_row is not None:
            rows = {self.single_row}
        else:
            ylo, yhi = self.vb.viewRange()[1]
            rows = {r for r in range(x.n_channels) if ylo - 2 * s <= -s * r <= yhi + 2 * s}
        shown = {}
        for r, c in enumerate(self._curves):
            if r in rows:
                c.setPos(0, 0.0 if self.single_row is not None else -s * r)
                c.show_curve()
                shown[r] = c
            else:
                c.hide_curve()
        self.feed.show(shown)
        self._update_channel_pens()
        self._refresh_regions()

    def _update_channel_pens(self):
        if self.sig is None:
            return
        n = self.sig.n_channels
        for i, (cid, c) in enumerate(zip(self.sig.channels, self._curves)):
            if self._is_own_bad(cid):
                key = "own"
            elif self._is_auto_bad(cid):
                key = "auto"
            elif self._is_up_bad(cid) and self.params.mode == "add":
                key = "up"
            else:
                key = "ok"
            if self._pen_keys[i] == key:
                continue
            self._pen_keys[i] = key
            if key == "ok":
                c.setPen(pg.mkPen(channel_color(i, n)))
            else:
                color = {"own": BAD_PEN, "auto": AUTO_BAD_PEN, "up": UP_BAD_PEN}[key]
                c.setPen(pg.mkPen(color, style=Qt.DotLine))

    # one channel in detail (as in the Signal view) -----------------------------------------------
    def set_single(self, row: int | None):
        """Show data row `row` alone, large, with a µV axis (None: all channels again)."""
        if self.sig is None or row == self.single_row:
            return
        if row is not None and not 0 <= row < self.sig.n_channels:
            return
        if self.single_row is None:
            self._stacked_y = self.vb.viewRange()[1]
        self.single_row = row
        self._apply_spacing(reset_y=False)
        if row is None:
            if self._stacked_y is not None:
                self.vb.setYRange(*self._stacked_y, padding=0)
            self._redraw()   # the rows of the restored range at once
        else:
            self.vb.setYRange(*self._data_range(row), padding=0)
            self.select_channel(self.sig.channels[row])

    def _data_range(self, row: int) -> tuple[float, float]:
        y = self.feed.sample(rows=[row])[0]   # in its file: short parts spread over it
        lo, hi = (float(v) for v in np.percentile(y, [0.01, 99.99])) if len(y) else (-1.0, 1.0)
        pad = 0.1 * (hi - lo or 1.0)
        return lo - pad, hi + pad

    def _scene_clicked(self, ev):
        """Double-click: that channel alone / back to all channels."""
        if not ev.double() or self.sig is None or ev.button() != Qt.MouseButton.LeftButton:
            return
        if self.single_row is not None:
            self.set_single(None)
            return
        y = self.vb.mapSceneToView(ev.scenePos()).y()
        row = int(round(-y / self.spacing))
        if 0 <= row < self.sig.n_channels:
            self.set_single(row)

    # measuring (nims/modlib/internal/widgets/measure.py) ----------------------------------------
    def _row_at(self, y: float):
        """Channel id of the trace at plot height y."""
        x = self.sig
        if x is None or not x.n_channels:
            return None
        if self.single_row is not None:
            return x.channels[self.single_row]
        row = int(round(-y / self.spacing))
        return x.channels[row] if 0 <= row < x.n_channels else None

    def _offset_of(self, channel):
        """Plot height of a channel's zero line (None when it is not drawn)."""
        x = self.sig
        if x is None or channel not in list(x.channels):
            return None
        row = x.row_of(channel)
        if self.single_row is not None:
            return 0.0 if row == self.single_row else None
        return -self.spacing * row

    def _refresh_regions(self):
        """Keep region items for the intervals around the view (own: editable; upstream, automatic: read-only)."""
        if self.sig is None:
            return
        a, b = self.vb.viewRange()[0]
        span = b - a
        lo, hi = a - span, b + span
        bounds = list(self._extent())
        for store, intervals, kind in ((self._own_items, self._own, "own"), (self._up_items, self._up_iv, "up"),
                                       (self._auto_items, self._auto_iv, "auto")):
            want = [_key(iv) for iv in intervals if iv[1] >= lo and iv[0] <= hi][:MAX_REGION_ITEMS]
            wanted = set(want)
            for k in list(store):
                item = store[k]
                if k not in wanted and not item.moving and not any(ln.moving for ln in item.lines):
                    self.vb.removeItem(item)
                    del store[k]
            for k in want:
                if k not in store:
                    item = _Region(self, k, kind, bounds)
                    self.vb.addItem(item)
                    store[k] = item
            if kind == "own":
                for k, item in store.items():
                    item.set_selected(self._selected is not None and _same(k, self._selected))

    # side panel -------------------------------------------------------------------------------
    def _fill_interval_list(self):
        self.iv_list.blockSignals(True)
        self.iv_list.clear()
        rows = ([("own", *iv) for iv in self._own] + [("up", *iv) for iv in self._up_iv]
                + [("auto", *iv) for iv in self._auto_iv])
        rows.sort(key=lambda r: r[1])
        for kind, a, b in rows[:5000]:
            text = f"{a:.3f} – {b:.3f} s  ({b - a:.3f})"
            it = QListWidgetItem({"up": "↑ ", "auto": "⚙ "}.get(kind, "") + text)
            it.setData(Qt.UserRole, (kind, a, b))
            if kind == "up":
                it.setForeground(QBrush(QColor(UP_COLOR)))
                it.setToolTip("Mark already on the input (upstream); right-click it in the plot to import")
            elif kind == "auto":
                it.setForeground(QBrush(QColor(AUTO_COLOR)))
                it.setToolTip("Found by the automatic detection; right-click it in the plot to copy it to your marks")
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
            auto = self._is_auto_bad(cid)
            label = self.sig.channel_label(i) + ("   ⚙ automatic bad" if auto else "   ↑ upstream bad" if up else "")
            if it.text() != label:
                it.setText(label)
            f = QFont(it.font())
            f.setItalic(up or auto)
            it.setFont(f)
            it.setForeground(QBrush(QColor(AUTO_COLOR)) if auto else QBrush(QColor(UP_COLOR)) if up else QBrush())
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
        if self.params.auto:
            auto_t = sum(b - a for a, b in self._auto_iv)
            parts.append(f"<span style='color:{AUTO_COLOR}'><b>Automatic</b>: {len(self._auto_iv)} interval(s), "
                         f"{auto_t:.2f} s<br>{len(self._auto_ch)} bad channel(s)</span>")
        if self._param_error:
            parts.append(f"<span style='color:#e53935'>Params: {self._param_error}</span>")
        self.summary.setText("<br>".join(parts))
        self.import_btn.setEnabled(bool(self._up_iv or self._up_ch))

    # helpers ---------------------------------------------------------------------------------
    def _is_own_bad(self, cid) -> bool:
        return any(c == cid or str(c) == str(cid) for c in self._own_ch)

    def _is_up_bad(self, cid) -> bool:
        return any(c == cid or str(c) == str(cid) for c in self._up_ch)

    def _is_auto_bad(self, cid) -> bool:
        return any(c == cid or str(c) == str(cid) for c in self._auto_ch)


register_window(BLOCK_NAME)(ArtifactRejectionWindow)
