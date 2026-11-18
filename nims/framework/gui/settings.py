"""The settings the app keeps between starts (last project folder, cache size, workers, figure style)."""
from __future__ import annotations

from PySide6.QtCore import QSettings


def app_settings() -> QSettings:
    return QSettings("NIMS Neuro", "NIMS Neuro")
