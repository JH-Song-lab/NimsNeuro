"""Channel spacing control: fine steps for small spacings, coarse steps for large ones.

Step size (µV) by current spacing:  < 100 → 10,  < 500 → 50,  < 1000 → 100,  < 5000 → 500,  else 1000.
Stepping snaps to the grid of the step, and stepping down from a boundary uses the finer step
(100 → 90, 500 → 450, 1000 → 900, 5000 → 4500).
Used by the spin boxes and the + / − keys of every stacked-channel view.
"""
from __future__ import annotations

import math

from PySide6.QtWidgets import QDoubleSpinBox

MIN_SPACING = 10.0
STEPS = [(100.0, 10.0), (500.0, 50.0), (1000.0, 100.0), (5000.0, 500.0)]
LARGE_STEP = 1000.0


def spacing_step(value: float, up: bool) -> float:
    """Step used when moving from `value` up or down."""
    v = value if up else value - 1e-9  # going down from a boundary: the finer step below it
    for limit, step in STEPS:
        if v < limit:
            return step
    return LARGE_STEP


def next_spacing(value: float, up: bool) -> float:
    """The next spacing on the step grid above / below `value`."""
    step = spacing_step(value, up)
    if up:
        new = math.floor(value / step + 1e-9) * step + step
    else:
        new = math.ceil(value / step - 1e-9) * step - step
    return max(MIN_SPACING, new)


class SpacingSpinBox(QDoubleSpinBox):
    """µV spin box whose arrows / wheel / PageUp-Down follow next_spacing()."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setRange(MIN_SPACING, 1e7)
        self.setDecimals(0)
        self.setSuffix(" µV")
        self.setKeyboardTracking(False)

    def set_unit(self, unit: str):
        """The signal's unit after the number ("" when its channels are in several units)."""
        self.setSuffix(f" {unit}" if unit else "")

    def stepBy(self, steps: int):
        value = self.value()
        for _ in range(abs(steps)):
            value = next_spacing(value, steps > 0)
        self.setValue(value)
