"""Block: Bad channel interpolation — replace each channel marked bad by the mean of its good neighbours.

Neighbours
  * Probe layout if known: when the channels are exactly those of a known electrode layout
    (nims/framework/datatype/probe.py, e.g. NIMS 32ch 8x4), the neighbours are the electrodes directly above,
    below, left and right on the probe grid (plus the four diagonal ones with "Include diagonals").
    Otherwise the channel id neighbours below are used.
  * Adjacent channel ids: the channels with id - 1 and id + 1 (the previous / next data row when the
    ids are not numbers).

Only good channels are averaged. A bad channel without any good neighbour is left unchanged (and
stays marked) with a warning. "Keep bad mark" decides whether interpolated channels stay marked bad
(they are then still left out of references, ICA, ...) or the mark is removed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nims.framework.core.params import param, to_dict
from nims.framework.core.registry import processor
from nims.framework.core.warnings import warn
from nims.framework.datatype import SignalData
from nims.framework.datatype.probe import LAYOUTS, ProbeLayout, row_grid

from ._shared import CATEGORY

BLOCK_NAME = "Bad channel interpolation"
AUTO = "Probe layout if known, else channel ids"
IDS = "Adjacent channel ids"


@dataclass
class BadChannelInterpParams:
    neighbours: str = param(AUTO, label="Neighbours", choices=[AUTO, IDS])
    diagonals: bool = param(False, label="Include diagonals", help="Probe layout only: also use the 4 diagonal electrodes")
    keep_mark: bool = param(False, label="Keep bad mark",
                            help="On = replaced channels stay marked bad; off = their bad mark is removed")


def matching_layout(channels: list) -> ProbeLayout | None:
    """A known layout whose electrodes are exactly these channel ids (id - 1 = grid number)."""
    if not channels or not all(isinstance(c, (int, np.integer)) for c in channels):
        return None
    ids = {int(c) - 1 for c in channels}
    for layout in LAYOUTS:
        grid_ids = {int(g) for g in layout.grid.ravel() if g >= 0}
        if grid_ids == ids and len(ids) == len(channels):
            return layout
    return None


def layout_neighbours(layout: ProbeLayout, channels: list, diagonals: bool) -> dict[int, list[int]]:
    """Data row -> neighbouring data rows on the probe grid."""
    grid = row_grid(layout, channels)
    steps = [(-1, 0), (1, 0), (0, -1), (0, 1)] + ([(-1, -1), (-1, 1), (1, -1), (1, 1)] if diagonals else [])
    out: dict[int, list[int]] = {}
    nr, nc = grid.shape
    for r in range(nr):
        for c in range(nc):
            if grid[r, c] < 0:
                continue
            out[int(grid[r, c])] = [int(grid[r + dr, c + dc]) for dr, dc in steps
                                    if 0 <= r + dr < nr and 0 <= c + dc < nc and grid[r + dr, c + dc] >= 0]
    return out


def id_neighbours(channels: list, row: int) -> list[int]:
    """Rows of channel id - 1 and id + 1 (previous / next row for non-numeric ids)."""
    c = channels[row]
    if isinstance(c, (int, np.integer)):
        index = {ch: i for i, ch in enumerate(channels)}
        return [index[k] for k in (c - 1, c + 1) if k in index]
    return [r for r in (row - 1, row + 1) if 0 <= r < len(channels)]


@processor(BLOCK_NAME, inputs={"in": SignalData}, outputs={"out": SignalData},
           params=BadChannelInterpParams, category=CATEGORY)
def bad_channel_interp(p: BadChannelInterpParams, **inputs) -> SignalData:
    """Replace bad channels by the mean of their good neighbours (probe layout or adjacent channel ids)."""
    x: SignalData = inputs["in"]
    bad = [c for c in dict.fromkeys(x.bad_channels) if c in set(x.channels)]
    if not bad:
        warn("No bad channels marked: data passed through unchanged.")
        return x.derive(x.data, {"op": BLOCK_NAME, **to_dict(p), "interpolated": []})
    layout = matching_layout(list(x.channels)) if p.neighbours == AUTO else None
    grid_nb = layout_neighbours(layout, list(x.channels), p.diagonals) if layout else None
    bad_rows = {x.row_of(c) for c in bad}

    y = np.array(x.data, dtype=np.float32, copy=True)
    done, failed, used = [], [], {}
    for c in bad:
        r = x.row_of(c)
        cand = grid_nb.get(r, []) if grid_nb is not None else id_neighbours(list(x.channels), r)
        nb = [k for k in cand if k not in bad_rows]
        if not nb:
            failed.append(c)
            continue
        y[r] = np.mean(np.asarray(x.data[nb], np.float64), axis=0)
        done.append(c)
        used[str(c)] = [x.channels[k] for k in nb]
    if failed:
        warn(f"No good neighbour for bad channel(s) {', '.join(map(str, failed))}: left unchanged.")
    step = {"op": BLOCK_NAME, **to_dict(p), "layout": layout.name if layout else "channel ids",
            "interpolated": done, "neighbours_used": used}
    marks = list(x.bad_channels) if p.keep_mark else [c for c in x.bad_channels if c not in set(done)]
    return x.derive(y, step, bad_channels=marks)
