"""Where each generated channel sits on the probe (µm, y up), for the signals that depend on space.

  * Grid (as the views' Auto layout): the channels in the same rows × columns grid the views use when a
    recording has no known probe, so Geometric Spikes / Spike geometry / Spatial 3D match it.
  * Linear (1 column): channel 1 at the top, one channel every `pitch` µm downwards (a depth probe).
  * 2 columns, staggered: odd channels on the left, even ones on the right half a step lower.
  * A built-in probe layout (e.g. NIMS 32ch 8x4): its contact positions; channels it has no contact for
    get NaN (no position: spatial signals leave them out).
"""
from __future__ import annotations

import numpy as np

from nims.framework.datatype.probe import LAYOUTS, auto_layout

AUTO_GRID = "Grid (as the views' Auto layout)"
LINEAR = "Linear (1 column)"
TWO_COLUMNS = "2 columns, staggered"
GENERATED = [AUTO_GRID, LINEAR, TWO_COLUMNS]
GEOMETRIES = GENERATED + [lay.name for lay in LAYOUTS]


def positions(geometry: str, n_ch: int, pitch: float) -> tuple[np.ndarray, list[int]]:
    """((n_ch, 2) x, y in µm of channels 1..n_ch, channels without a position)."""
    pos = np.full((n_ch, 2), np.nan)
    ids = list(range(1, n_ch + 1))
    i = np.arange(n_ch)
    if geometry == LINEAR:
        pos[:, 0], pos[:, 1] = 0.0, (n_ch - 1 - i) * pitch
    elif geometry == TWO_COLUMNS:
        rows = (n_ch + 1) // 2
        pos[:, 0] = (i % 2) * pitch
        pos[:, 1] = (rows - 1 - i // 2) * pitch - (i % 2) * pitch / 2
    else:
        lay = next((lay for lay in LAYOUTS if lay.name == geometry), None)
        if lay is None:                              # the auto grid (also for an unknown name)
            lay = auto_layout(ids).copy(pitch_x=pitch, pitch_y=pitch)
            lay.positions_from_grid()
        for c in lay.contacts:
            if 1 <= c.channel <= n_ch:
                pos[c.channel - 1] = c.x, c.y
    missing = [c for c in ids if np.isnan(pos[c - 1, 0])]
    return pos, missing


def distances(pos: np.ndarray, points: np.ndarray) -> np.ndarray:
    """(n_points, n_ch) distance in the probe plane from each point (x, y) to each channel (inf = none)."""
    d = np.hypot(points[:, None, 0] - pos[None, :, 0], points[:, None, 1] - pos[None, :, 1])
    return np.where(np.isnan(d), np.inf, d)


def extent(pos: np.ndarray) -> tuple[float, float, float, float]:
    """(x min, x max, y min, y max) of the channels that have a position."""
    ok = ~np.isnan(pos[:, 0])
    if not ok.any():
        return 0.0, 0.0, 0.0, 0.0
    return (float(pos[ok, 0].min()), float(pos[ok, 0].max()), float(pos[ok, 1].min()), float(pos[ok, 1].max()))
