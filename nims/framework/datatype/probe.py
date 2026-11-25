"""Electrode layouts: where each channel sits on the probe — as a grid cell and in µm.

A ProbeLayout is a list of contacts. Each contact has
    channel     the channel id in the recording (1-based, as shown everywhere)
    row, col    its cell in the grid (row 0 = top), used by the small-multiple views
                (Geometric Spikes, Spike geometry, Spatial 3D)
    x, y        its position in µm (y up), written to probeinterface / Kilosort files
Positions follow the grid (col × pitch_x, rows from the top × pitch_y) until they are set by hand
or imported. `grid[r, c]` is the 0-based channel number (channel id - 1) at a cell; -1 = empty.

Layouts come from: the built-in list below, the user's library and the project's probes folder
(nims/framework/io/probe_files.py, nims/framework/gui/probes), and the recording itself when its file gives the
electrodes' positions on the probe (from_recording: SignalData.electrodes, frame "probe"). The NIMS 32-channel 8x4
layout is the legacy UItest.py one.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np

BUILT_IN, LIBRARY, PROJECT, AUTO, RECORDING = "built-in", "library", "project", "auto", "recording"
FROM_RECORDING = "From the recording"


@dataclass
class Contact:
    channel: int
    row: int
    col: int
    x: float = 0.0
    y: float = 0.0


@dataclass
class ProbeLayout:
    name: str
    contacts: list[Contact] = field(default_factory=list)
    rows: int = 1
    cols: int = 1
    pitch_x: float = 50.0          # µm between grid columns
    pitch_y: float = 50.0          # µm between grid rows
    contact_size: float = 15.0     # µm (diameter / side)
    contact_shape: str = "circle"  # "circle" / "square"
    origin: str = BUILT_IN         # built-in / library / project / auto
    path: str | None = None        # file it was read from

    @classmethod
    def from_grid(cls, name: str, grid, **kw) -> "ProbeLayout":
        """From a grid of 0-based channel numbers (-1 = empty); positions follow the grid."""
        grid = np.asarray(grid, int)
        lay = cls(name, rows=int(grid.shape[0]), cols=int(grid.shape[1]), **kw)
        lay.contacts = [Contact(int(grid[r, c]) + 1, r, c) for r in range(lay.rows) for c in range(lay.cols)
                        if grid[r, c] >= 0]
        lay.positions_from_grid()
        return lay

    # grid ---------------------------------------------------------------------------------
    @property
    def grid(self) -> np.ndarray:
        g = np.full((self.rows, self.cols), -1, dtype=int)
        for c in self.contacts:
            if 0 <= c.row < self.rows and 0 <= c.col < self.cols:
                g[c.row, c.col] = c.channel - 1
        return g

    @property
    def shape(self):
        return self.rows, self.cols

    @property
    def channels(self) -> list[int]:
        return [c.channel for c in self.contacts]

    def contact_at(self, row: int, col: int) -> Contact | None:
        return next((c for c in self.contacts if c.row == row and c.col == col), None)

    def contact_of(self, channel: int) -> Contact | None:
        return next((c for c in self.contacts if c.channel == channel), None)

    def grid_position(self, row: int, col: int) -> tuple[float, float]:
        return col * self.pitch_x, (self.rows - 1 - row) * self.pitch_y

    def positions_from_grid(self):
        for c in self.contacts:
            c.x, c.y = self.grid_position(c.row, c.col)

    def resize(self, rows: int, cols: int):
        """New grid size; contacts outside it are removed."""
        self.rows, self.cols = max(1, int(rows)), max(1, int(cols))
        self.contacts = [c for c in self.contacts if c.row < self.rows and c.col < self.cols]

    def set_cell(self, row: int, col: int, channel: int | None):
        """Put `channel` in a cell (None empties it). A channel lives in one cell only: it leaves its old one."""
        self.contacts = [c for c in self.contacts if not (c.row == row and c.col == col)
                         and (channel is None or c.channel != channel)]
        if channel is not None:
            self.contacts.append(Contact(int(channel), row, col, *self.grid_position(row, col)))
        self.contacts.sort(key=lambda c: (c.row, c.col))

    def swap_cells(self, a: tuple[int, int], b: tuple[int, int]):
        ca, cb = self.contact_at(*a), self.contact_at(*b)
        for c, (r, k) in ((ca, b), (cb, a)):
            if c is not None:
                c.row, c.col = r, k
                c.x, c.y = self.grid_position(r, k)
        self.contacts.sort(key=lambda c: (c.row, c.col))

    def fill(self, order: str = "rows", first: int = 1, from_bottom: bool = False, snake: bool = False):
        """Number every cell: order "rows" (left → right) or "columns" (top → bottom), from `first`."""
        cells = []
        rows = list(range(self.rows))[::-1] if from_bottom else list(range(self.rows))
        if order == "rows":
            for i, r in enumerate(rows):
                cs = list(range(self.cols))
                cells += [(r, c) for c in (cs[::-1] if snake and i % 2 else cs)]
        else:
            for i, c in enumerate(range(self.cols)):
                cells += [(r, c) for r in (rows[::-1] if snake and i % 2 else rows)]
        self.contacts = [Contact(first + i, r, c) for i, (r, c) in enumerate(cells)]
        self.positions_from_grid()
        self.contacts.sort(key=lambda c: (c.row, c.col))

    def copy(self, **changes) -> "ProbeLayout":
        new = copy.deepcopy(self)
        for k, v in changes.items():
            setattr(new, k, v)
        return new

    def fits(self, channels: list) -> bool:
        ids = {int(c) for c in channels if isinstance(c, (int, np.integer))}
        return bool(ids & set(self.channels))


def grid_from_positions(contacts: list[Contact], tolerance: float | None = None) -> tuple[int, int]:
    """Give contacts with only µm positions grid cells: distinct x → columns, distinct y → rows (top first).

    Returns (rows, cols). Positions closer than `tolerance` (default: half the smallest gap) share a line."""
    if not contacts:
        return 1, 1

    def levels(values, reverse):
        v = np.unique(np.round(np.asarray(values, float), 6))
        gaps = np.diff(v)
        tol = tolerance if tolerance is not None else (0.5 * gaps[gaps > 0].min() if (gaps > 0).any() else 1.0)
        groups = [v[0]]
        for a in v[1:]:
            if a - groups[-1] > tol:
                groups.append(a)
        groups = groups[::-1] if reverse else groups
        return groups, tol

    xs, xt = levels([c.x for c in contacts], False)
    ys, yt = levels([c.y for c in contacts], True)
    for c in contacts:
        c.col = int(np.argmin([abs(c.x - g) for g in xs]))
        c.row = int(np.argmin([abs(c.y - g) for g in ys]))
    return len(ys), len(xs)


NIMS_32_8x4 = ProbeLayout.from_grid("NIMS 32ch 8x4", np.array(
    [[26, 24, 23, 21],
     [27, 25, 22, 20],
     [29, 28, 19, 18],
     [31, 30, 17, 16],
     [6, 7, 8, 9],
     [4, 5, 10, 11],
     [2, 3, 12, 13],
     [0, 1, 14, 15]]))

LAYOUTS = [NIMS_32_8x4]


def from_recording(channels: list, electrodes: dict | None, name: str = FROM_RECORDING) -> ProbeLayout | None:
    """The layout the recording's file gives: its channels' probe positions (µm) as contacts, the grid made from
    the positions. None when the file gives no probe positions for these channels (integer ids only)."""
    contacts = []
    for c in channels:
        e = (electrodes or {}).get(str(c)) or {}
        if e.get("frame") != "probe" or "x" not in e or "y" not in e:
            continue
        if not isinstance(c, (int, np.integer)) or isinstance(c, bool):
            continue
        contacts.append(Contact(int(c), 0, 0, float(e["x"]), float(e["y"])))
    if not contacts:
        return None
    rows, cols = grid_from_positions(contacts)
    xs = sorted({c.x for c in contacts})
    ys = sorted({c.y for c in contacts})
    def step(v):
        d = [b - a for a, b in zip(v, v[1:]) if b - a > 1e-9]
        return float(min(d)) if d else 50.0
    return ProbeLayout(name, contacts, rows=rows, cols=cols, pitch_x=step(xs), pitch_y=step(ys), origin=RECORDING)


def auto_layout(channels: list) -> ProbeLayout:
    """Row-major grid of the given channels, for recordings without a known probe."""
    n = len(channels)
    cols = max(1, int(math.ceil(math.sqrt(n))))
    rows = max(1, int(math.ceil(n / cols)))
    grid = np.full(rows * cols, -1)
    grid[:n] = [int(c) - 1 if isinstance(c, (int, np.integer)) else i for i, c in enumerate(channels)]
    return ProbeLayout.from_grid(f"Auto {rows}x{cols}", grid.reshape(rows, cols), origin=AUTO)


def layouts_for(channels: list, extra: list | None = None) -> list[ProbeLayout]:
    """Layouts that contain at least one of these channels (`extra` first, then the built-in ones),
    then the automatic one. Names already listed are not repeated (a project copy wins)."""
    out, seen = [], set()
    for lay in list(extra or []) + LAYOUTS:
        if lay.name not in seen and lay.fits(channels):
            seen.add(lay.name)
            out.append(lay)
    return out + [auto_layout(channels)]


def row_grid(layout: ProbeLayout, channels: list) -> np.ndarray:
    """The layout's grid translated to data rows of `channels` (-1 where a channel is absent)."""
    index = {int(c) - 1: i for i, c in enumerate(channels) if isinstance(c, (int, np.integer))}
    if layout.origin == AUTO:
        index = {int(c) - 1 if isinstance(c, (int, np.integer)) else i: i for i, c in enumerate(channels)}
    return np.vectorize(lambda g: index.get(int(g), -1))(layout.grid)
