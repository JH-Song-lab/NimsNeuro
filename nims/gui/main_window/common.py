"""Shared constants/helpers of the main window modules."""
from __future__ import annotations

from PySide6.QtCore import QPointF

from ..canvas.scene import GRID


APP_NAME = "NIMS Neuro"


def _snap(p: QPointF) -> tuple[float, float]:
    return (round(p.x() / GRID) * GRID, round(p.y() / GRID) * GRID)
