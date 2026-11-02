"""Helpers shared by the readers."""
from __future__ import annotations

import os


def source_info(path: str, fmt: str) -> dict:
    return {"format": fmt, "path": os.path.abspath(path), "name": os.path.basename(os.path.normpath(path))}
