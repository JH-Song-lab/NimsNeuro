"""Measure the traces: pick a point and read its value (Signal view, Spike Detection, Artifact rejection).

    Ctrl + click          pin a point (any time)
    Measure mode (C)      the value under the mouse is shown as it moves; a click pins that point
    Esc                   remove the points (pressed again, or with no points: leave measure mode)

A point is a real sample of the nearest trace, not the mouse position: the row under the mouse gives the
channel, and of the samples within a few pixels of the mouse the one drawn closest to it is taken, so
clicking the tip of a spike gives its peak even when the view is zoomed out. Two pinned points (A, B) also
show their difference (Δ time, Δ value in the channel's unit); a third click starts again from A. The values are
in a 3 × 3 table (rows A, B, Δ; columns channel, time, value) floating at the top right of the plot; in measure
mode the point
under the mouse is previewed (grey) in the row the next click fills, so Δ follows the mouse once A is pinned.

The owner tells the tool where its traces are:
    signal()            the SignalData drawn (None: nothing)
    row_at(y)           channel id of the trace at plot height y (None: no trace there)
    offset_of(channel)  plot height of that channel's zero line (None: the channel is not drawn now)
and calls refresh() after anything that moves the traces (new data, spacing, one channel / all channels).
Add `button` (Measure mode on / off) to the window's controls; the table places itself on the plot.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import QFrame, QGridLayout, QLabel, QToolButton

SEARCH_PIXELS = 3          # samples within this many pixels of the mouse are candidates
MAX_SEARCH = 200_000       # at most this many samples on each side
POINT_COLOR = (216, 27, 96)
NAMES = ("A", "B")


@dataclass
class Point:
    channel: object
    index: int             # sample index in the signal


class MeasureTool(QObject):
    def __init__(self, plot: pg.PlotWidget, signal: Callable, row_at: Callable, offset_of: Callable):
        super().__init__(plot)
        self.plot = plot
        self.vb = plot.plotItem.getViewBox()
        self.signal, self.row_at, self.offset_of = signal, row_at, offset_of
        self.points: list[Point] = []
        self.hover: Point | None = None
        self.mode = False

        self.button = QToolButton()
        self.button.setText("Measure (C)")
        self.button.setCheckable(True)
        self.button.setToolTip("Show the value under the mouse; click to pin a point (two points: their difference). "
                               "Ctrl+click pins a point at any time. Esc removes the points.")
        self.button.toggled.connect(self.set_mode)
        self.panel = MeasurePanel(plot)
        self.vb.sigResized.connect(lambda *_: self.panel.place(self.vb))

        self._pinned = pg.ScatterPlotItem(size=9, pen=pg.mkPen("w", width=1.5), brush=pg.mkBrush(*POINT_COLOR))
        self._hover_dot = pg.ScatterPlotItem(size=11, pen=pg.mkPen(POINT_COLOR, width=2), brush=None)
        self._labels = [pg.TextItem(name, color=POINT_COLOR, anchor=(0.5, 1.4)) for name in NAMES]
        for item in (self._pinned, self._hover_dot, *self._labels):
            item.setZValue(50)
            self.plot.addItem(item, ignoreBounds=True)
        for lab in self._labels:
            lab.setVisible(False)

        # kept here so that events arriving while the window closes never ask the (maybe deleted) plot again
        self._scene, self._viewport = plot.scene(), plot.viewport()
        self._scene.installEventFilter(self)
        self._scene.sigMouseMoved.connect(self._moved)
        self._viewport.installEventFilter(self)
        plot.installEventFilter(self)

    # mode / points -----------------------------------------------------------------------
    def set_mode(self, on: bool):
        self.mode = bool(on)
        if self.button.isChecked() != self.mode:
            self.button.setChecked(self.mode)
        self.plot.setCursor(Qt.CrossCursor if self.mode else Qt.ArrowCursor)
        if not self.mode:
            self.hover = None
        self.refresh()

    def pin(self, point: Point | None):
        """Pin `point` as A, or as B when only A is pinned (a third point starts again from A)."""
        if point is None:
            return
        self.points = [self.points[0], point] if len(self.points) == 1 else [point]
        self.refresh()

    def clear(self):
        self.points = []
        self.refresh()

    def value(self, point: Point) -> tuple[float, float] | None:
        """(time s, value) of a point, or None when its channel / sample is not in the signal."""
        x = self.signal()
        if x is None or point.channel not in list(x.channels) or not 0 <= point.index < x.n_samples:
            return None
        return x.t0 + point.index / x.fs, float(x.data[x.row_of(point.channel), point.index])

    def locate(self, vx: float, vy: float) -> Point | None:
        """The sample drawn nearest to view position (vx, vy) on the trace at that height."""
        x = self.signal()
        if x is None or not x.n_samples:
            return None
        ch = self.row_at(vy)
        off = None if ch is None else self.offset_of(ch)
        if off is None:
            return None
        n = x.n_samples
        center = min(max(int(round((vx - x.t0) * x.fs)), 0), n - 1)
        px = abs(self.vb.viewPixelSize()[0]) if self.vb.width() else 0.0
        half = min(MAX_SEARCH, int(math.ceil(px * x.fs * SEARCH_PIXELS)))
        i0, i1 = max(0, center - half), min(n, center + half + 1)
        seg = np.asarray(x.data[x.row_of(ch), i0:i1], dtype=np.float64)
        if not len(seg):
            return None
        return Point(ch, i0 + int(np.argmin(np.abs(off + seg - vy))))

    # drawing -----------------------------------------------------------------------------
    def refresh(self):
        """Redraw the points (after new data, spacing or layout); points no longer in the signal are dropped."""
        self.points = [p for p in self.points if self.value(p) is not None]
        spots = []
        for i, lab in enumerate(self._labels):
            pos = self._pos(self.points[i]) if i < len(self.points) else None
            lab.setVisible(pos is not None)
            if pos is not None:
                lab.setPos(*pos)
                spots.append(pos)
        self._pinned.setData([p[0] for p in spots], [p[1] for p in spots])
        hp = self._pos(self.hover) if self.mode and self.hover is not None else None
        self._hover_dot.setData([hp[0]] if hp else [], [hp[1]] if hp else [])
        self.panel.show_rows(self.rows(), visible=self.mode or bool(self.points))

    def _pos(self, point: Point) -> tuple[float, float] | None:
        v = self.value(point)
        off = self.offset_of(point.channel) if v is not None else None
        return None if off is None else (v[0], off + v[1])

    def rows(self) -> list[tuple[list[str], bool]]:
        """The table: rows A, B, Δ of [channel, time, value] and whether the row is a preview (the point under the
        mouse in measure mode, shown in the row the next click fills)."""
        a, b = (self.points + [None, None])[:2]
        preview_a = preview_b = False
        hover = self.hover if self.mode and self.hover is not None and self.value(self.hover) is not None else None
        if hover is not None and not self.points:
            a, preview_a = hover, True
        elif hover is not None and len(self.points) == 1:
            b, preview_b = hover, True
        out = [([f"{name}   {self._channel(p)}", *self._time_value(p)] if p is not None else [name, "", ""], prev)
               for name, p, prev in (("A", a, preview_a), ("B", b, preview_b))]
        if a is not None and b is not None:
            (ta, va), (tb, vb) = self.value(a), self.value(b)
            same = a.channel == b.channel
            ua, ub = self._unit(a), self._unit(b)
            dv = f"{vb - va:+.2f} {ua}" if ua == ub else f"{vb - va:+.2f} ({ua} → {ub})"
            out.append((["Δ" + ("" if same else f"   {self._channel(a)} → {self._channel(b)}"),
                         _format_dt(tb - ta), dv], preview_b))
        else:
            out.append((["Δ", "", ""], False))
        return out

    def _channel(self, p: Point) -> str:
        x = self.signal()
        return f"ch {x.channel_label(x.row_of(p.channel))}"

    def _unit(self, p: Point) -> str:
        x = self.signal()
        return x.unit_of(p.channel) if hasattr(x, "unit_of") else "µV"

    def _time_value(self, p: Point) -> list[str]:
        t, v = self.value(p)
        return [f"{t:.5f} s", f"{v:.2f} {self._unit(p)}"]

    # events ------------------------------------------------------------------------------
    def _moved(self, scene_pos):
        if not self.mode:
            return
        if not self.vb.sceneBoundingRect().contains(scene_pos):
            hover = None
        else:
            p = self.vb.mapSceneToView(scene_pos)
            hover = self.locate(p.x(), p.y())
        if hover != self.hover:
            self.hover = hover
            self.refresh()

    def eventFilter(self, obj, e):
        t = e.type()
        if obj is self._scene and t in (QEvent.GraphicsSceneMousePress, QEvent.GraphicsSceneMouseRelease,
                                        QEvent.GraphicsSceneMouseDoubleClick):
            return self._mouse(e)
        if obj is self._viewport and t == QEvent.Leave and self.hover is not None:
            self.hover = None
            self.refresh()
        if obj is self.plot and t == QEvent.KeyPress:
            return self._key(e)
        return False

    def _mouse(self, e) -> bool:
        """Measure-mode clicks and Ctrl+clicks on the traces pin a point; they do nothing else (no selection,
        no drag). Clicks elsewhere (axes) and other clicks are left alone."""
        ctrl = bool(e.modifiers() & Qt.ControlModifier)
        if e.button() != Qt.LeftButton or not (self.mode or ctrl) \
                or not self.vb.sceneBoundingRect().contains(e.scenePos()):
            return False
        if e.type() == QEvent.GraphicsSceneMousePress:
            p = self.vb.mapSceneToView(e.scenePos())
            point = self.locate(p.x(), p.y())
            if point is None and ctrl and not self.mode:
                self.clear()
            else:
                self.pin(point)
        e.accept()
        return True

    def _key(self, e) -> bool:
        if e.modifiers() & (Qt.ControlModifier | Qt.AltModifier):
            return False
        if e.key() == Qt.Key_C:
            self.set_mode(not self.mode)
            return True
        if e.key() == Qt.Key_Escape and (self.points or self.mode):
            if self.points:
                self.clear()
            else:
                self.set_mode(False)
            return True
        return False


def _format_dt(dt: float) -> str:
    return f"{dt * 1e3:+.3f} ms" if abs(dt) < 1.0 else f"{dt:+.5f} s"


class MeasurePanel(QFrame):
    """3 × 3 table (rows A, B, Δ; columns channel, time, value) floating at the top right of the plot area.
    Mouse clicks go through it to the traces, and it never changes the size of the plot."""

    def __init__(self, plot: pg.PlotWidget):
        super().__init__(plot)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setObjectName("measurePanel")
        self.setStyleSheet("#measurePanel { background: rgba(255,255,255,235); border: 1px solid #f48fb1;"
                           " border-radius: 4px; }")
        grid = QGridLayout(self)
        grid.setContentsMargins(8, 4, 8, 4)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(2)
        self.cells = [[QLabel() for _ in range(3)] for _ in range(3)]
        for r, row in enumerate(self.cells):
            for c, lab in enumerate(row):
                lab.setAlignment((Qt.AlignLeft if c == 0 else Qt.AlignRight) | Qt.AlignVCenter)
                grid.addWidget(lab, r, c)
        self.hide()

    def show_rows(self, rows, visible: bool):
        for (texts, preview), labels in zip(rows, self.cells):
            for c, (text, lab) in enumerate(zip(texts, labels)):
                lab.setText(text)
                color = "#9e9e9e" if preview else ("#ad1457" if c == 0 else "#263238")
                lab.setStyleSheet(f"color:{color};" + ("font-style:italic;" if preview else "font-weight:600;"
                                                       if c == 0 else ""))
        if visible:
            self.adjustSize()
            self.place()
        self.setVisible(visible)

    def place(self, vb=None):
        """Top right corner of the plot area (inside the axes)."""
        plot = self.parentWidget()
        vb = vb or plot.plotItem.getViewBox()
        rect = plot.mapFromScene(vb.sceneBoundingRect()).boundingRect()
        self.move(max(0, rect.right() - self.width() - 6), rect.top() + 6)
