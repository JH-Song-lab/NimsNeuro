"""Shared constants/helpers of the main window modules."""
from __future__ import annotations

from PySide6.QtCore import QPointF

from nims import __version__

from ..canvas.scene import GRID


APP_NAME = "NIMS Neuro"
APP_TITLE = f"{APP_NAME} {'.'.join(__version__.split('.')[:2])}"   # window title: "NIMS Neuro 2.0"


def _snap(p: QPointF) -> tuple[float, float]:
    return (round(p.x() / GRID) * GRID, round(p.y() / GRID) * GRID)
