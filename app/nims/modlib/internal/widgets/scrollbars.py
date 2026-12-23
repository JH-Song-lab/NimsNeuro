"""Scrollbars kept in sync with a plot's view range (legacy nPlotWidget behaviour).

    plot.plotItem.sigXRangeChanged → show_range(bar, a, b, lo, hi, SCALE)   view moved: move the bar
    bar.valueChanged               → plot.setXRange(*bar_range(bar, value, SCALE), padding=0)

`scale` turns plot units into scrollbar steps (QScrollBar is integer only): 1000 for seconds (1 ms
steps), 1 for µV offsets of stacked channels.
"""
from __future__ import annotations

from PySide6.QtWidgets import QScrollBar


def show_range(bar: QScrollBar, a: float, b: float, lo: float, hi: float, scale: float = 1.0):
    """Show the visible range [a, b] of the extent [lo, hi] on `bar` (without emitting valueChanged)."""
    span = b - a
    bar.blockSignals(True)
    bar.setPageStep(max(1, int(span * scale)))
    bar.setRange(int(lo * scale), int(max(lo, hi - span) * scale))
    bar.setValue(int(a * scale))
    bar.blockSignals(False)


def bar_range(bar: QScrollBar, value: int, scale: float = 1.0) -> tuple[float, float]:
    """The view range the bar at `value` stands for."""
    a = value / scale
    return a, a + bar.pageStep() / scale
