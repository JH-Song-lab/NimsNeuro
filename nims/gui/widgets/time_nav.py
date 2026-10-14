"""Wheel and keyboard paging for every plot with a time axis (Signal Viewer, Spike Viewer trace, scopes ...).

    wheel                 move in time (a tenth of the visible span per notch; touchpad sideways too)
    Ctrl + wheel          zoom time around the mouse
    Shift + wheel         stacked channels: move up / down by channels; one channel: amplitude zoom
    ← / →                 a quarter of the screen;  Shift + ← / →, PageUp / PageDown: a whole screen
    Home / End            start / end of the recording
    ↑ / ↓                 previous / next channel (`on_channel`), else move by one channel (`y_step`)

The filter sits on the PlotWidget (keys) and its viewport (wheel), so it runs before pyqtgraph's own
wheel zoom. Dragging and right-drag zoom keep working as before. Click the plot to give it the keys.
"""
from __future__ import annotations

from typing import Callable

import pyqtgraph as pg
from PySide6.QtCore import QEvent, QObject, Qt

WHEEL_FRACTION = 0.1   # of the visible span per wheel notch
ZOOM_STEP = 0.8        # span factor per Ctrl+wheel notch (zoom in)
KEY_FRACTION = 0.25    # ← / →
MIN_SPAN = 1e-3        # s


class TimeNav(QObject):
    """Install with TimeNav(plot); optional hooks:

    y_step()            spacing between stacked channels (µV): Shift+wheel / ↑ ↓ move the view by it
    on_channel(step)    ↑ / ↓ go to the previous (-1) / next (+1) channel instead
    on_shift_wheel(n)   replaces the Shift+wheel action (n = notches, + = up)
    keys                False when the window already handles the arrow keys itself
    """

    def __init__(self, plot: pg.PlotWidget, y_step: Callable[[], float] | None = None, keys: bool = True):
        super().__init__(plot)
        self.plot = plot
        self.vb = plot.plotItem.getViewBox()
        self.y_step = y_step
        self.on_channel: Callable[[int], None] | None = None
        self.on_shift_wheel: Callable[[float], None] | None = None
        plot.viewport().installEventFilter(self)
        if keys:
            plot.setFocusPolicy(Qt.StrongFocus)
            plot.installEventFilter(self)

    # extent ----------------------------------------------------------------------------
    def _x_extent(self) -> tuple[float, float]:
        lo, hi = self.vb.state["limits"]["xLimits"]
        if lo is None or hi is None:
            (blo, bhi), _ = self.vb.childrenBounds() or ((None, None), None)
            lo = blo if lo is None else lo
            hi = bhi if hi is None else hi
        if lo is None or hi is None or hi <= lo:
            a, b = self.vb.viewRange()[0]
            return (a if lo is None else lo), (b if hi is None else hi)
        return float(lo), float(hi)

    def _set_x(self, a: float, span: float):
        t0, t1 = self._x_extent()
        span = min(max(span, MIN_SPAN), max(t1 - t0, MIN_SPAN))
        a = min(max(a, t0), max(t0, t1 - span))
        self.vb.setXRange(a, a + span, padding=0)

    # actions ---------------------------------------------------------------------------
    def scroll(self, fraction: float):
        """Move the view by `fraction` of its width (+ = later)."""
        a, b = self.vb.viewRange()[0]
        self._set_x(a + fraction * (b - a), b - a)

    def zoom(self, factor: float, center: float | None = None):
        """Multiply the visible time span by `factor` (< 1 zooms in), keeping `center` in place."""
        a, b = self.vb.viewRange()[0]
        c = (a + b) / 2 if center is None else min(max(center, a), b)
        span = (b - a) * factor
        self._set_x(c - (c - a) * factor, span)

    def jump(self, to_end: bool):
        a, b = self.vb.viewRange()[0]
        t0, t1 = self._x_extent()
        self._set_x(t1 - (b - a) if to_end else t0, b - a)

    def move_y(self, steps: float):
        """Stacked channels: move the view up (+) / down (-) by `steps` channels."""
        s = float(self.y_step())
        lo, hi = self.vb.viewRange()[1]
        lim_lo, lim_hi = self.vb.state["limits"]["yLimits"]
        d = steps * s
        if lim_hi is not None:
            d = min(d, lim_hi - hi)
        if lim_lo is not None:
            d = max(d, lim_lo - lo)
        self.vb.setYRange(lo + d, hi + d, padding=0)

    def zoom_y(self, factor: float, center: float | None = None):
        lo, hi = self.vb.viewRange()[1]
        c = (lo + hi) / 2 if center is None else center
        self.vb.setYRange(c - (c - lo) * factor, c + (hi - c) * factor, padding=0)

    # events ----------------------------------------------------------------------------
    def eventFilter(self, obj, e):
        t = e.type()
        if t == QEvent.Wheel and obj is self.plot.viewport():
            return self._wheel(e)
        if t == QEvent.KeyPress and obj is self.plot:
            return self._key(e)
        return False

    def _mouse_view(self, e):
        p = self.vb.mapSceneToView(self.plot.mapToScene(e.position().toPoint()))
        return p.x(), p.y()

    def _wheel(self, e) -> bool:
        d = e.angleDelta()
        mods = e.modifiers()
        # Qt may turn Shift+wheel into a sideways wheel; a touchpad gives both
        notches = (d.y() or d.x()) / 120.0
        if not notches:
            return False
        if mods & Qt.ControlModifier:
            x, _ = self._mouse_view(e)
            self.zoom(ZOOM_STEP ** notches, x)
        elif mods & Qt.ShiftModifier:
            if self.on_shift_wheel is not None:
                self.on_shift_wheel(notches)
            elif self.y_step is not None:
                self.move_y(notches)
            else:
                _, y = self._mouse_view(e)
                self.zoom_y(ZOOM_STEP ** notches, y)
        else:
            # wheel down (or a sideways swipe towards the right) → later in time
            amount = d.y() if abs(d.y()) >= abs(d.x()) else d.x()
            self.scroll(-WHEEL_FRACTION * amount / 120.0)
        e.accept()
        return True

    def _key(self, e) -> bool:
        k = e.key()
        shift = bool(e.modifiers() & Qt.ShiftModifier)
        if k in (Qt.Key_Left, Qt.Key_Right):
            sign = 1 if k == Qt.Key_Right else -1
            self.scroll(sign * (1.0 if shift else KEY_FRACTION))
        elif k in (Qt.Key_PageUp, Qt.Key_PageDown):
            self.scroll(1.0 if k == Qt.Key_PageDown else -1.0)
        elif k in (Qt.Key_Home, Qt.Key_End):
            self.jump(k == Qt.Key_End)
        elif k in (Qt.Key_Up, Qt.Key_Down):
            step = -1 if k == Qt.Key_Up else 1
            if self.on_channel is not None:
                self.on_channel(step)
            elif self.y_step is not None:
                self.move_y(-step)
            else:
                return False
        else:
            return False
        return True
