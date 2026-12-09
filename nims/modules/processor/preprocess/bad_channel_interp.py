"""Block: Bad channel interpolation — replace each channel marked bad by the mean of its good neighbours.

Neighbours
  * Electrode positions if known: the electrodes closest to the bad one — those within 1.1 × the distance to its
    nearest electrode, or 1.5 × with "Include diagonals" (on a regular grid: the 4, or 8, around it; on a head:
    the ring of electrodes around it). The positions come from the channel map chosen in the block's window
    (double-click the block: one of the probe or head maps of the project, the library or the built-in presets),
    else from the recording's file (SignalData.electrodes). A bad channel without a position — or data without
    positions at all — uses the channel id neighbours below.
  * Adjacent channel ids: the channels with id - 1 and id + 1 (the previous / next data row when the
    ids are not numbers).

Only good channels are averaged. A bad channel without any good neighbour is left unchanged (and
stays marked) with a warning. "Keep bad mark" decides whether interpolated channels stay marked bad
(they are then still left out of references, ICA, ...) or the mark is removed.

The chosen map is kept in the block (its contacts and positions), so the result is the same on another PC and
after the map is changed or deleted in the library.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from nims.api import signal_bytes
from nims.api import (MAP_HEAD, MAP_PROBE, ChannelMap, Contact, SignalData, attach_plot, data_rows,
                      map_from_recording, param, processor, to_dict, top_view, warn)


BLOCK_NAME = "Bad channel interpolation"
AUTO = "Electrode positions if known, else channel ids"
OLD_AUTO = "Probe layout if known, else channel ids"     # the same choice, as saved before
IDS = "Adjacent channel ids"
NEAR, NEAR_DIAGONAL = 1.1, 1.5     # neighbour radius, in distances to the nearest electrode


@dataclass
class BadChannelInterpParams:
    neighbours: str = param(AUTO, label="Neighbours", choices=[AUTO, IDS])
    diagonals: bool = param(False, label="Include diagonals",
                            help="Electrode positions: also the diagonal electrodes (up to 1.5 × the distance to "
                                 "the nearest electrode instead of 1.1 ×)")
    keep_mark: bool = param(False, label="Keep bad mark",
                            help="On = replaced channels stay marked bad; off = their bad mark is removed")
    channel_map: str = param("", label="Channel map", hidden=True)   # map_to_text of the map chosen in the window

    def __post_init__(self):
        if self.neighbours == OLD_AUTO:      # workspaces saved before positions came from channel maps
            self.neighbours = AUTO


# the chosen map, kept in the block ---------------------------------------------------------------------------
def map_to_text(cmap: ChannelMap | None) -> str:
    """The map as the block keeps it ("" = none chosen: the recording's positions, if any)."""
    if cmap is None:
        return ""
    return json.dumps({"name": cmap.name, **{k: getattr(cmap, k) for k in KEPT_FIELDS},
                       "contacts": [[c.channel, c.x, c.y, c.z, c.name, c.row, c.col] for c in cmap.contacts]})


KEPT_FIELDS = ("kind", "match", "origin", "subject", "rows", "cols", "pitch_x", "pitch_y", "contact_size",
               "contact_shape")      # besides the name and the contacts (grid cell and position each)


def map_from_text(text: str) -> ChannelMap | None:
    if not text:
        return None
    d = json.loads(text)
    contacts = []
    for ch, x, y, z, nm, *cell in d["contacts"]:
        row, col = (int(cell[0]), int(cell[1])) if len(cell) == 2 else (0, 0)
        contacts.append(Contact(int(ch), row, col, float(x), float(y), float(z), str(nm)))
    m = ChannelMap(d["name"], contacts)
    for k in KEPT_FIELDS:
        if k in d:
            setattr(m, k, d[k])
    return m


def recording_map(x) -> ChannelMap | None:
    """The positions the recording's file gives (probe positions first, else head positions): the map used when
    none is chosen."""
    for kind in (MAP_PROBE, MAP_HEAD):
        m = map_from_recording(list(x.channels), x.electrodes, kind=kind, names=list(x.channel_names or []))
        if m is not None:
            return m
    return None


def used_map(p: BadChannelInterpParams, x) -> ChannelMap | None:
    """The map whose positions the block uses (None: adjacent channel ids)."""
    if p.neighbours != AUTO:
        return None
    return map_from_text(p.channel_map) or recording_map(x)


def row_positions(cmap: ChannelMap, x) -> tuple[dict[int, np.ndarray], dict[int, tuple]]:
    """Data row -> position (x, y, z) of the map's contacts that are in the data, and -> (x, y) to draw them (a
    head map seen from above)."""
    rows = data_rows(cmap, list(x.channels), list(x.channel_names or []))
    flat = top_view(cmap)[0] if cmap.kind == MAP_HEAD else np.array([[c.x, c.y] for c in cmap.contacts], float)
    pos, drawn = {}, {}
    for i, (r, c) in enumerate(zip(rows, cmap.contacts)):
        if r >= 0 and r not in pos:
            pos[r] = np.array([c.x, c.y, c.z], float)
            drawn[r] = (float(flat[i][0]), float(flat[i][1]))
    return pos, drawn


def position_neighbours(pos: dict[int, np.ndarray], diagonals: bool) -> dict[int, list[int]]:
    """Data row -> rows of the electrodes within the neighbour radius of it (module docstring). Electrodes at the
    same place count as neighbours; the radius comes from the nearest electrode elsewhere. Fewer than 2 electrodes
    placed: none (the channel ids are used)."""
    rows = sorted(pos)
    if len(rows) < 2:
        return {}
    pts = np.array([pos[r] for r in rows])
    d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(axis=-1))
    np.fill_diagonal(d, np.inf)
    out = {}
    for i, r in enumerate(rows):
        apart = d[i][(d[i] > 0) & np.isfinite(d[i])]
        radius = float(apart.min()) * (NEAR_DIAGONAL if diagonals else NEAR) if len(apart) else 0.0
        out[r] = [rows[j] for j in np.flatnonzero(d[i] <= radius)]
    return out


def id_neighbours(channels: list, row: int) -> list[int]:
    """Rows of channel id - 1 and id + 1 (previous / next row for non-numeric ids)."""
    c = channels[row]
    if isinstance(c, (int, np.integer)):
        index = {ch: i for i, ch in enumerate(channels)}
        return [index[k] for k in (c - 1, c + 1) if k in index]
    return [r for r in (row - 1, row + 1) if 0 <= r < len(channels)]


@dataclass
class InterpView:
    """What the window draws: the positions used (data row -> x, y), the bad rows and the neighbours used."""
    map_name: str
    unit: str
    positions: dict = field(default_factory=dict)      # row -> (x, y)
    bad: list = field(default_factory=list)            # rows
    used: dict = field(default_factory=dict)           # bad row -> neighbour rows
    labels: dict = field(default_factory=dict)         # row -> channel label


def memory(p: BadChannelInterpParams, inputs) -> int:
    """Bytes needed: a copy of the signal and the float64 work of each bad channel (nothing when none is bad)."""
    x = inputs.get("in")
    n_bad = len(set(x.bad_channels) & set(x.channels))
    return int(1.1 * signal_bytes(x)) + 32 * x.n_samples * n_bad if n_bad else int(0.05 * signal_bytes(x))


@processor(BLOCK_NAME, inputs={"in": SignalData}, outputs={"out": SignalData},
           params=BadChannelInterpParams, window=BLOCK_NAME, memory=memory)
def bad_channel_interp(p: BadChannelInterpParams, **inputs) -> SignalData:
    """Replace bad channels by the mean of their good neighbours (electrode positions or adjacent channel ids)."""
    x: SignalData = inputs["in"]
    cmap = used_map(p, x)
    pos, drawn = row_positions(cmap, x) if cmap is not None else ({}, {})
    settings = {k: v for k, v in to_dict(p).items() if k != "channel_map"}   # the map: by its name ("layout")
    labels = {r: x.channel_label(r) for r in range(x.n_channels)}
    view = InterpView(map_name=cmap.name if cmap is not None else "", unit=cmap.unit if cmap is not None else "",
                      positions=drawn, labels=labels)
    bad = [c for c in dict.fromkeys(x.bad_channels) if c in set(x.channels)]
    if not bad:
        warn("No bad channels marked: data passed through unchanged.")
        return attach_plot(x.derive(x.data, {"op": BLOCK_NAME, **settings, "interpolated": []}), view)
    near = position_neighbours(pos, p.diagonals)
    bad_rows = {x.row_of(c) for c in bad}

    y = np.array(x.data, dtype=np.float32, copy=True)
    done, failed, unplaced, used = [], [], [], {}
    for c in bad:
        r = x.row_of(c)
        if r in near:
            cand = near[r]
        else:
            cand = id_neighbours(list(x.channels), r)
            if cmap is not None:
                unplaced.append(c)
        nb = [k for k in cand if k not in bad_rows]
        if not nb:
            failed.append(c)
            continue
        y[r] = np.mean(np.asarray(x.data[nb], np.float64), axis=0)
        done.append(c)
        used[str(c)] = [x.channels[k] for k in nb]
    if unplaced:
        warn(f"Bad channel(s) {', '.join(map(str, unplaced))} are not on the channel map '{cmap.name}': "
             f"interpolated from the adjacent channel ids.")
    if failed:
        warn(f"No good neighbour for bad channel(s) {', '.join(map(str, failed))}: left unchanged.")
    step = {"op": BLOCK_NAME, **settings, "layout": cmap.name if cmap is not None else "channel ids",
            "interpolated": done, "neighbours_used": used}
    marks = list(x.bad_channels) if p.keep_mark else [c for c in x.bad_channels if c not in set(done)]
    view.bad = sorted(bad_rows)
    view.used = {x.row_of(c): [x.row_of(k) for k in used[str(c)]] for c in done}
    return attach_plot(x.derive(y, step, bad_channels=marks), view)
