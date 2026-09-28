"""Helpers shared by the readers."""
from __future__ import annotations

import os

import numpy as np


def source_info(path: str, fmt: str) -> dict:
    return {"format": fmt, "path": os.path.abspath(path), "name": os.path.basename(os.path.normpath(path))}


def small_header(d: dict) -> dict:
    """Drop bulky arrays from a reader result dict, keep the rest as header."""
    return {k: v for k, v in d.items() if not (isinstance(v, np.ndarray) and v.size > 64)}
