"""Electrode layouts: where each channel sits on the probe grid.

`grid[r, c]` is the 0-based channel number (channel id - 1) at grid position (r, c); -1 = empty.
The NIMS 32-channel 8x4 layout is the one hard-coded in the legacy UItest.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class ProbeLayout:
    name: str
    grid: np.ndarray

    @property
    def shape(self):
        return self.grid.shape


NIMS_32_8x4 = ProbeLayout("NIMS 32ch 8x4", np.array(
    [[26, 24, 23, 21],
     [27, 25, 22, 20],
     [29, 28, 19, 18],
     [31, 30, 17, 16],
     [6, 7, 8, 9],
     [4, 5, 10, 11],
     [2, 3, 12, 13],
     [0, 1, 14, 15]]))

LAYOUTS = [NIMS_32_8x4]


def auto_layout(channels: list) -> ProbeLayout:
    """Row-major grid of the given channels, for recordings without a known probe."""
    n = len(channels)
    cols = max(1, int(math.ceil(math.sqrt(n))))
    rows = max(1, int(math.ceil(n / cols)))
    grid = np.full(rows * cols, -1)
    grid[:n] = [int(c) - 1 if isinstance(c, (int, np.integer)) else i for i, c in enumerate(channels)]
    return ProbeLayout(f"Auto {rows}x{cols}", grid.reshape(rows, cols))


def layouts_for(channels: list) -> list[ProbeLayout]:
    """Known layouts that contain at least one of these channels, then the automatic one."""
    ids = {int(c) - 1 for c in channels if isinstance(c, (int, np.integer))}
    fitting = [l for l in LAYOUTS if ids & set(l.grid.ravel().tolist())]
    return fitting + [auto_layout(channels)]


def row_grid(layout: ProbeLayout, channels: list) -> np.ndarray:
    """The layout's grid translated to data rows of `channels` (-1 where a channel is absent)."""
    index = {int(c) - 1: i for i, c in enumerate(channels) if isinstance(c, (int, np.integer))}
    if layout.name.startswith("Auto"):
        index = {int(c) - 1 if isinstance(c, (int, np.integer)) else i: i for i, c in enumerate(channels)}
    return np.vectorize(lambda g: index.get(int(g), -1))(layout.grid)
