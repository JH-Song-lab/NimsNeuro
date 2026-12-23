"""Editor window of the "Time editor" block (double-click the block, or "Edit…" on it).

  * How to split: "Set each output" (default), "Equal parts" (N) or "Fixed length" (L s × N).
  * Set each output: one row per output port with its Start and End time in seconds from the start
    of the recording ("to the end" = until the end of the data). The same ranges are drawn as bars over
    the signal below: drag a bar to move it, drag its edges to change start / end.
  * "+ Output" adds a range after the last one; "Split evenly" fills N equal outputs.

Every change is stored in the block (text "0-10; 10-20; 30-end") right away, so Live mode recomputes
downstream. To join pieces of time into one signal, use Stitch (time) after this block.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (QAbstractSpinBox, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QGridLayout,
                               QHBoxLayout, QLabel, QPushButton, QRadioButton, QScrollArea, QSpinBox, QToolButton,
                               QVBoxLayout, QWidget)

from nims.api import LazyArray, collect_warnings as collect
from nims.api.gui import ViewerWindow, channel_color, link_time_axis, register_window
from nims.modlib.internal.widgets.trace_feed import TraceFeed
from nims.modules.editor.time_editor import (BLOCK_NAME, MAX_PARTS, fmt_time, format_ranges, parse_range,
                                             range_texts, segments)

MODE_LABELS = [("Ranges", "Set each output"), ("Equal parts", "Equal parts"), ("Fixed length", "Fixed length")]
MAX_POINTS = 4000  # min/max pairs drawn for the background signal
BIG = 1e7


def _spin(maximum: float = BIG) -> QDoubleSpinBox:
    w = QDoubleSpinBox()
    w.setRange(0.0, maximum)
    w.setDecimals(3)
    w.setSuffix(" s")
    w.setSingleStep(1.0)
    w.setKeyboardTracking(False)  # valueChanged only when typing is finished (or arrows)
    w.setButtonSymbols(QAbstractSpinBox.UpDownArrows)
    w.setMinimumWidth(96)
    return w


class _Row:
    """Widgets of one output row."""

    def __init__(self, owner, index: int):
        self.port = QLabel()
        self.start, self.end = _spin(), _spin()
        self.to_end = QCheckBox("to the end")
        self.length = QLabel()
        self.length.setStyleSheet("color:#607d8b;")
        self.remove = QToolButton()
        self.remove.setText("✕")
        self.remove.setToolTip("Remove this output")
        self.index = index
        self.start.valueChanged.connect(lambda *_: owner._row_edited(self.index, "start"))
        self.end.valueChanged.connect(lambda *_: owner._row_edited(self.index, "end"))
        self.to_end.toggled.connect(lambda *_: owner._row_edited(self.index, "to_end"))
        self.remove.clicked.connect(lambda: owner.remove_output(self.index))

    def widgets(self):
        return [self.port, self.start, self.end, self.to_end, self.length, self.remove]

    def set(self, a: float, b: float | None, duration: float | None):
        for w in (self.start, self.end, self.to_end):
            w.blockSignals(True)
        top = duration if duration else BIG
        self.start.setMaximum(top)
        self.end.setMaximum(top)
        self.start.setValue(a)
        self.to_end.setChecked(b is None)
        self.end.setValue(top if b is None and duration else (b if b is not None else a))
        self.end.setEnabled(b is not None)
        for w in (self.start, self.end, self.to_end):
            w.blockSignals(False)

    def value(self) -> tuple[float, float | None]:
        return self.start.value(), (None if self.to_end.isChecked() else self.end.value())


@register_window(BLOCK_NAME)
class TimeEditorWindow(ViewerWindow):
    wants_inputs = True
    accepts_lazy = True    # a recording still in its file: the plot reads what is around the view
    wants_outputs = False  # previews are computed here from the input length

    # UI ---------------------------------------------------------------------------------
    def build(self, body: QWidget):
        self.input = None
        self.rows: list[_Row] = []
        self.regions: list[pg.LinearRegionItem] = []
        self._syncing = True
        self.link_box.setVisible(False)
        self.resize(1050, 720)

        # how to split
        self.mode_group = QButtonGroup(self)
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("<b>How to split:</b>"))
        self.mode_buttons = {}
        for mode, label in MODE_LABELS:
            b = QRadioButton(label)
            self.mode_group.addButton(b)
            self.mode_buttons[mode] = b
            b.toggled.connect(lambda on, m=mode: on and self._option(mode=m))
            mode_row.addWidget(b)
            if mode == "Equal parts":
                self.parts_spin = QSpinBox()
                self.parts_spin.setRange(1, MAX_PARTS)
                self.parts_spin.setSuffix(" outputs")
                self.parts_spin.setKeyboardTracking(False)
                self.parts_spin.valueChanged.connect(lambda v: self._option(parts=int(v)))
                mode_row.addWidget(self.parts_spin)
            if mode == "Fixed length":
                self.length_spin = _spin()
                self.length_spin.setToolTip("Length of each output")
                self.length_spin.valueChanged.connect(lambda v: self._option(length=float(v)))
                mode_row.addWidget(self.length_spin)
        mode_row.addStretch()
        self.info = QLabel("no input yet")
        self.info.setStyleSheet("color:#607d8b;")
        mode_row.addWidget(self.info)

        # one row per output
        self.grid_host = QWidget()
        self.grid = QGridLayout(self.grid_host)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(10)
        for c, text in enumerate(["Output", "Start", "End", "", "Length", ""]):
            lab = QLabel(f"<b>{text}</b>")
            self.grid.addWidget(lab, 0, c)
        self.grid.setColumnStretch(6, 1)
        holder = QWidget()  # rows stay at the top of the box
        hl = QVBoxLayout(holder)
        hl.setContentsMargins(6, 6, 6, 6)
        hl.addWidget(self.grid_host)
        hl.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(holder)
        scroll.setMinimumHeight(150)
        self.ranges_box = scroll

        add = QPushButton("+ Output")
        add.setToolTip("Add an output with the next range of time")
        add.clicked.connect(self.add_output)
        self.even_spin = QSpinBox()
        self.even_spin.setRange(1, MAX_PARTS)
        self.even_spin.setValue(4)
        even = QPushButton("Split evenly")
        even.setToolTip("Replace the outputs with this many equal ranges covering the whole recording")
        even.clicked.connect(lambda: self.split_evenly(self.even_spin.value()))
        self.range_buttons = QWidget()
        rb = QHBoxLayout(self.range_buttons)
        rb.setContentsMargins(0, 0, 0, 0)
        rb.addWidget(add)
        rb.addSpacing(20)
        rb.addWidget(even)
        rb.addWidget(QLabel("into"))
        rb.addWidget(self.even_spin)
        rb.addWidget(QLabel("outputs"))
        rb.addStretch()

        # signal with one draggable bar per output
        self.channel_combo = QComboBox()
        self.channel_combo.currentIndexChanged.connect(lambda *_: self._draw_signal())
        self.plot = pg.PlotWidget()
        self.plot.setMenuEnabled(False)
        self.plot.setMouseEnabled(x=True, y=False)
        self.plot.setLabel("bottom", "Time from the start of the recording", units="s")
        self.plot.hideAxis("left")
        self.curve = pg.PlotCurveItem(pen=pg.mkPen((120, 144, 156)))
        self.plot.addItem(self.curve)
        self.feed = TraceFeed(self.plot.plotItem.getViewBox())   # a recording still in its file: around the view
        self._from_zero = None   # (input, the same signal with its time from 0: this plot's time axis)
        self.message = QLabel()
        self.message.setWordWrap(True)
        plot_head = QHBoxLayout()
        plot_head.addWidget(QLabel("<b>Drag the bars</b> to move an output's range, or their edges to resize it."))
        plot_head.addStretch()
        plot_head.addWidget(QLabel("Signal:"))
        plot_head.addWidget(self.channel_combo)

        lay = QVBoxLayout(body)
        lay.setContentsMargins(8, 0, 8, 8)
        lay.addLayout(mode_row)
        lay.addWidget(self.ranges_box, 2)
        lay.addWidget(self.range_buttons)
        lay.addLayout(plot_head)
        lay.addWidget(self.plot, 3)
        lay.addWidget(self.message)
        self._syncing = False
        self.sync_from_params()

    # data -------------------------------------------------------------------------------
    @property
    def duration(self) -> float | None:
        x = self.input
        return float(x.duration) if x is not None and x.n_samples else None

    def on_data(self, result: dict):
        x = (result.get("inputs") or {}).get("in")
        if x is not self.input:
            self.input = x
            self._fill_channels()
            if x is not None:
                self.info.setText(f"Recording: {x.duration:g} s  ·  {x.fs:g} Hz")
                self.status(f"input: {x.duration:g} s")
            self._draw_signal()
        self.sync_from_params()

    def _fill_channels(self):
        keep = self.channel_combo.currentData()
        self.channel_combo.blockSignals(True)
        self.channel_combo.clear()
        x = self.input
        if x is not None:
            for i in range(x.n_channels):
                self.channel_combo.addItem(x.channel_label(i), i)
            self.channel_combo.setCurrentIndex(max(self.channel_combo.findData(keep), 0))
        self.channel_combo.blockSignals(False)

    def _draw_signal(self):
        x = self.input
        row = self.channel_combo.currentData()
        if x is None or row is None or not x.n_samples:
            self.feed.set_signal(None)
            self.curve.setData([], [])
            return
        if isinstance(x.data, LazyArray):
            self._draw_from_file(x, row)
            return
        self.feed.set_signal(None)
        y = np.asarray(x.data[row], dtype=np.float64)
        step = max(1, len(y) // MAX_POINTS)
        n = len(y) // step * step
        if step > 1 and n:
            blocks = y[:n].reshape(-1, step)
            y2 = np.column_stack([blocks.min(axis=1), blocks.max(axis=1)]).ravel()
            t2 = np.repeat(np.arange(len(blocks)) * step / x.fs, 2)
        else:
            y2, t2 = y, np.arange(len(y)) / x.fs
        lo, hi = (np.nanpercentile(y2, [0.5, 99.5]) if len(y2) else (0.0, 1.0))
        span = (hi - lo) or 1.0
        self.curve.setData(t2, (np.clip(y2, lo, hi) - lo) / span)  # 0..1, behind the bars
        self.plot.setYRange(-0.05, 1.05, padding=0)
        link_time_axis(self.plot, offset=float(getattr(x, "t0", 0.0)))   # Link time: this axis starts at 0
        self.plot.setXRange(0, x.duration, padding=0.01)

    def _draw_from_file(self, x, row: int):
        """A recording still in its file: the channel around the view (min / max of the whole recording when
        zoomed out), squeezed into 0..1 from a sample of it."""
        if self._from_zero is None or self._from_zero[0] is not x:
            self._from_zero = (x, x.derive(x.data, t0=0.0))
        self.feed.set_signal(self._from_zero[1])
        s = self.feed.sample(rows=[row])[0]
        lo, hi = (float(v) for v in np.nanpercentile(s, [0.5, 99.5])) if len(s) else (0.0, 1.0)
        span = (hi - lo) or 1.0
        self.plot.setYRange(-0.05, 1.05, padding=0)
        link_time_axis(self.plot, offset=float(getattr(x, "t0", 0.0)))   # Link time: this axis starts at 0
        self.plot.setXRange(0, x.duration, padding=0.01)
        self.feed.show({row: self.curve}, map_y={row: lambda v: (np.clip(v, lo, hi) - lo) / span})

    # params -> widgets ---------------------------------------------------------------------
    def ranges(self) -> list[tuple[float, float | None]]:
        out = []
        for i, text in enumerate(range_texts(self.params.ranges), start=1):
            try:
                out.append(parse_range(text, i))
            except ValueError:
                out.append((0.0, None))
        return out or [(0.0, None)]

    def show_params(self):
        self.sync_from_params()

    def sync_from_params(self):
        p = self.params
        self._syncing = True
        try:
            self.mode_buttons.get(p.mode, self.mode_buttons["Ranges"]).setChecked(True)
            self.parts_spin.setValue(int(p.parts))
            self.length_spin.setValue(float(p.length))
        finally:
            self._syncing = False
        manual = p.mode == "Ranges"
        self.parts_spin.setEnabled(p.mode != "Ranges")
        self.length_spin.setEnabled(p.mode == "Fixed length")
        self.ranges_box.setEnabled(manual)
        self.range_buttons.setEnabled(manual)
        ranges = self.ranges()
        if [r.value() for r in self.rows] != ranges or any(r.start.maximum() != (self.duration or BIG)
                                                           for r in self.rows):
            self._fill_rows(ranges)
        self._update_preview()

    def _fill_rows(self, ranges):
        while len(self.rows) > len(ranges):
            row = self.rows.pop()
            for w in row.widgets():
                self.grid.removeWidget(w)
                w.deleteLater()
        while len(self.rows) < len(ranges):
            row = _Row(self, len(self.rows))
            for c, w in enumerate(row.widgets()):
                self.grid.addWidget(w, len(self.rows) + 1, c)
            self.rows.append(row)
        for i, (row, (a, b)) in enumerate(zip(self.rows, ranges)):
            row.port.setText(f"out{i + 1}")
            row.set(a, b, self.duration)
            row.remove.setEnabled(len(ranges) > 1)

    # widgets -> params ---------------------------------------------------------------------
    def write_ranges(self, ranges, **other):
        changes = dict(other)
        text = format_ranges(ranges)
        if text != self.params.ranges:
            changes["ranges"] = text
        if changes:
            self.set_params(**changes)
        self.sync_from_params()

    def _option(self, **changes):
        if self._syncing:
            return
        if any(getattr(self.params, k) != v for k, v in changes.items()):
            self.set_params(**changes)
            self.sync_from_params()

    def _row_edited(self, i: int, which: str = ""):
        if self._syncing:
            return
        ranges = [r.value() for r in self.rows]
        a, b = ranges[i]
        if b is not None and b <= a:  # keep the range valid while typing: push the other end
            if which == "start":
                b = a + max(self._min_len(), 0.001)
            else:
                a = max(0.0, b - max(self._min_len(), 0.001))
                if b <= a:
                    b = a + 0.001
            ranges[i] = (a, b)
        self.write_ranges(ranges)

    def _min_len(self) -> float:
        x = self.input
        return 1.0 / x.fs if x is not None and x.fs else 0.001

    def add_output(self):
        ranges = self.ranges()
        dur = self.duration
        a, b = ranges[-1]
        end = (dur if b is None else b) if (b is not None or dur) else None
        if end is None or (dur is not None and end >= dur):
            new = (0.0, None)
        else:
            length = end - a
            new = (end, min(end + length, dur) if dur else end + length)
            if dur is not None and new[1] >= dur:
                new = (end, None)
        self.write_ranges(ranges + [new])

    def remove_output(self, i: int):
        ranges = self.ranges()
        if len(ranges) > 1 and 0 <= i < len(ranges):
            del ranges[i]
            self.write_ranges(ranges)

    def split_evenly(self, n: int):
        dur = self.duration
        if dur is None:
            self._note("Connect a signal first: the ranges are computed from its length.", warn=True)
            return
        edges = np.linspace(0.0, dur, n + 1)
        ranges = [(float(round(a, 3)), None if i == n - 1 else float(round(b, 3)))
                  for i, (a, b) in enumerate(zip(edges, edges[1:]))]
        self.write_ranges(ranges, mode="Ranges")

    # preview ----------------------------------------------------------------------------
    def _note(self, text: str, warn: bool = False):
        self.message.setStyleSheet(f"color:{'#e65100' if warn else '#607d8b'};")
        self.message.setText(text)

    def _update_preview(self):
        x, dur = self.input, self.duration
        manual = self.params.mode == "Ranges"
        notes, warn = [], False
        segs = None
        if x is not None and dur:
            try:
                with collect() as w:
                    segs = segments(self.params, x.n_samples, x.fs)
                notes += [m.split(": ", 1)[-1] for m in w.messages]
                warn = bool(w.messages)
            except ValueError as e:
                notes.append(str(e).split(": ", 1)[-1])
                warn = True
        if segs is not None:
            spans = [(a / x.fs, b / x.fs) for a, b in segs]
        else:
            spans = [(a, b if b is not None else (dur or a + 1.0)) for a, b in self.ranges()] if manual else []
        for row, (a, b) in zip(self.rows, spans if manual else []):
            row.length.setText(f"{b - a:g} s")
        self._draw_regions(spans, movable=manual)
        if not manual and segs is not None:
            notes.insert(0, ", ".join(f"out{i + 1}: {fmt_time(a)}–{fmt_time(b)} s" for i, (a, b) in enumerate(spans)))
        self._note("  ·  ".join(notes) if notes else "", warn)

    def _draw_regions(self, spans, movable: bool):
        top = self.duration or max([b for _, b in spans] + [1.0])
        if len(spans) == len(self.regions) and all(r.movable == movable for r in self.regions):
            for r, (a, b) in zip(self.regions, spans):  # same bars: just move them
                r.blockSignals(True)
                r.setBounds((0, top))
                r.setRegion((a, b))
                r.blockSignals(False)
            return
        for r in self.regions:
            self.plot.removeItem(r)
        self.regions = []
        n = max(len(spans), 1)
        for i, (a, b) in enumerate(spans):
            lane = (1 - (i + 1) / n, 1 - i / n)
            color = channel_color(i, n, 70)
            r = pg.LinearRegionItem(values=(a, b), movable=movable, brush=color, bounds=(0, top),
                                    span=(lane[0] + 0.02 / n, lane[1] - 0.02 / n),
                                    pen=pg.mkPen(channel_color(i, n), width=2),
                                    hoverBrush=channel_color(i, n, 120))
            label = pg.InfLineLabel(r.lines[0], f"out{i + 1}", position=1 - (i + 0.5) / n, anchors=[(0, 0.5), (0, 0.5)])
            label.setColor(channel_color(i, n))
            r.setZValue(10 + i)
            if movable:
                r.sigRegionChanged.connect(lambda item, k=i: self._region_moving(k, item))
                r.sigRegionChangeFinished.connect(lambda item, k=i: self._region_moved(k, item))
            self.plot.addItem(r)
            self.regions.append(r)

    def _region_values(self, i: int, item) -> tuple[float, float | None]:
        a, b = item.getRegion()
        dur = self.duration
        a = max(0.0, round(a, 3))
        b = round(b, 3)
        was_to_end = self.rows[i].to_end.isChecked() if i < len(self.rows) else False
        if dur is not None and (b >= dur - self._min_len() or (was_to_end and abs(b - dur) < 1e-6)):
            return a, None
        return a, b

    def _region_moving(self, i: int, item):
        """While dragging: show the numbers (no recompute yet)."""
        if i < len(self.rows):
            a, b = self._region_values(i, item)
            self._syncing = True
            try:
                self.rows[i].set(a, b, self.duration)
                hi = b if b is not None else (self.duration or a)
                self.rows[i].length.setText(f"{hi - a:g} s")
            finally:
                self._syncing = False

    def _region_moved(self, i: int, item):
        """Drag finished: store the new range (Live mode recomputes)."""
        ranges = self.ranges()
        if 0 <= i < len(ranges):
            ranges[i] = self._region_values(i, item)
            # store outside the item's own signal handler (the bars may be rebuilt)
            QTimer.singleShot(0, lambda: self.write_ranges(ranges))
