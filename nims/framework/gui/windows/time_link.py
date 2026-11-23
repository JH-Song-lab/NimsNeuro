"""Time link bus: windows with "Link time" ticked show the same time range.

A window marks each plot whose x axis is time with `link_time_axis(plot, kind)`; the window base
(nims/framework/gui/windows/base.py) shows the "Link time" box when it has such a plot, sends the range when the
plot is zoomed / panned / scrolled, and sets every marked plot of the same kind when another window sends one.

Kinds (only plots of the same kind follow each other):
    TIME_RECORDING   time in the recording, s (Signal.t0 + sample / fs: the x axis of the Signal view)
    TIME_EVENT       time from the event onset, s (epochs, PSTH, epoch time-frequency)

A plot drawn in other units or from another origin says how its axis maps to that time:
    time = offset + axis value * scale      (ms axis: scale=0.001; axis from the start of the data: offset=t0)
"""
from __future__ import annotations

import pyqtgraph as pg
from PySide6.QtCore import QObject, Signal

TIME_RECORDING = "recording"
TIME_EVENT = "event"

_ATTR = "_nims_time"            # (kind, scale, offset) on a pg.PlotItem


class TimeBus(QObject):
    # kind, start (s), end (s), sender window
    rangeChanged = Signal(str, float, float, object)


time_bus = TimeBus()


def _item(plot):
    return plot.plotItem if hasattr(plot, "plotItem") else plot


def link_time_axis(plot, kind: str | None = TIME_RECORDING, scale: float = 1.0, offset: float = 0.0):
    """Mark the x axis of `plot` (PlotWidget or PlotItem) as time of `kind`; None: not time (any more).

    Call it again when the mapping changes (e.g. new data with another t0)."""
    item = _item(plot)
    setattr(item, _ATTR, None if kind is None else (kind, float(scale) or 1.0, float(offset)))
    if not getattr(item, "_nims_time_hooked", False):
        item._nims_time_hooked = True
        item.getViewBox().sigXRangeChanged.connect(lambda _vb, r, it=item: _moved(it, r))


def time_kind(plot) -> str | None:
    spec = getattr(_item(plot), _ATTR, None)
    return spec[0] if spec else None


def _window_of(item):
    scene = item.scene()
    views = scene.views() if scene is not None else []
    return views[0].window() if views else None


def _moved(item, r):
    spec = getattr(item, _ATTR, None)
    if not spec:
        return
    win = _window_of(item)
    hook = getattr(win, "_time_from_plot", None)
    if hook is not None:
        kind, scale, offset = spec
        hook(kind, offset + float(r[0]) * scale, offset + float(r[1]) * scale)


def time_plots(window) -> list:
    """Every marked plot (pg.PlotItem) inside `window`."""
    out, seen = [], set()
    for view in window.findChildren(pg.GraphicsView):
        scene = view.scene()
        if scene is None:
            continue
        for it in scene.items():
            if isinstance(it, pg.PlotItem) and getattr(it, _ATTR, None) and id(it) not in seen:
                seen.add(id(it))
                out.append(it)
    return out


def plot_time_range(item) -> tuple[float, float]:
    """The time range (s) a marked plot shows."""
    _kind, scale, offset = getattr(item, _ATTR)
    a, b = item.getViewBox().viewRange()[0]
    return offset + a * scale, offset + b * scale


def show_time_range(item, t0: float, t1: float):
    """Show t0…t1 (s) on a marked plot (its limits keep it inside its own data)."""
    _kind, scale, offset = getattr(item, _ATTR)
    item.setXRange((t0 - offset) / scale, (t1 - offset) / scale, padding=0)
