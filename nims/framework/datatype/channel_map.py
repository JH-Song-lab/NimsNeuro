"""Channel maps: where each channel sits — on a probe (a grid and µm) or on the head / body (mm, 3D).

A ChannelMap is a list of contacts, of one of two kinds:
    PROBE   each contact has
                channel     the channel id in the recording (1-based, as shown everywhere)
                row, col    its cell in the grid (row 0 = top), used by the small-multiple views
                            (Geometric Spikes, Spike geometry, Spatial 3D)
                x, y        its position in µm (y up), written to probeinterface / Kilosort files
            Positions follow the grid (col × pitch_x, rows from the top × pitch_y) until they are set by hand
            or imported. `grid[r, c]` is the 0-based channel number (channel id - 1) at a cell; -1 = empty.
    HEAD    each contact has a position x, y, z in mm on the head or body and usually an electrode name ("Fz").
            No grid: the grid views list probe maps only. Its subject says how the positions are meant:
                HUMAN, MONKEY   x right, y to the nose, z up, from the head's centre; drawn as seen from above
                RAT, MOUSE      stereotaxic x = ML, y = AP, z = DV from bregma; drawn flat on the skull
                OTHER           x, y on the user's picture (image, image_width mm wide); drawn flat on it
How a contact finds its data row (data_rows): match BY_CHANNEL = its channel id; BY_NAME = its name against the
recording's channel names (standard montages and montage files, whose electrodes have names, not channel ids).

Maps come from: the built-in list below, MNE's standard montages (nims/framework/io/montages.py), the user's
library and the project's channel_maps folder (nims/framework/io/channel_map_files.py, nims/framework/gui/channel_maps),
and the recording itself when its file gives the electrodes' positions (from_recording: SignalData.electrodes,
frame "probe" for a probe map, frame "head" for a head map). The NIMS 32-channel 8x4 layout is the legacy UItest.py one.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np

BUILT_IN, LIBRARY, PROJECT, AUTO, RECORDING = "built-in", "library", "project", "auto", "recording"
FROM_RECORDING = "From the recording"
PROBE, HEAD = "probe", "head"                  # kinds of map
BY_CHANNEL, BY_NAME = "channel", "name"        # how contacts find their data rows
KIND_TEXT = {PROBE: "Probe (µm grid)", HEAD: "Head / body (mm, 3D)"}
UNIT = {PROBE: "µm", HEAD: "mm"}
# whose head a head map is: how its positions are read and drawn
HUMAN, MONKEY, RAT, MOUSE, OTHER = "human", "monkey", "rat", "mouse", "other"
SUBJECTS = (HUMAN, MONKEY, RAT, MOUSE, OTHER)
SUBJECT_TEXT = {HUMAN: "Human", MONKEY: "Monkey (macaque)", RAT: "Rat", MOUSE: "Mouse", OTHER: "Other (your picture)"}
FLAT = (RAT, MOUSE, OTHER)       # positions drawn as they are (x, y), not a sphere seen from above
AXES = {HUMAN: ("X", "Y", "Z"), MONKEY: ("X", "Y", "Z"), RAT: ("ML", "AP", "DV"), MOUSE: ("ML", "AP", "DV"),
        OTHER: ("X", "Y", "Z")}
LAMBDA_AP = {RAT: -9.0, MOUSE: -4.2}    # mm from bregma (Paxinos & Watson rat / Paxinos & Franklin mouse atlases)


@dataclass
class Contact:
    channel: int
    row: int
    col: int
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0                 # head maps only
    name: str = ""                 # electrode name ("Fz"); head maps matched by name use it


@dataclass
class ChannelMap:
    name: str
    contacts: list[Contact] = field(default_factory=list)
    rows: int = 1
    cols: int = 1
    pitch_x: float = 50.0          # µm between grid columns
    pitch_y: float = 50.0          # µm between grid rows
    contact_size: float = 15.0     # µm (diameter / side); mm on a head map
    contact_shape: str = "circle"  # "circle" / "square"
    origin: str = BUILT_IN         # built-in / library / project / auto / recording
    path: str | None = None        # file it was read from
    kind: str = PROBE              # PROBE / HEAD
    match: str = BY_CHANNEL        # BY_CHANNEL / BY_NAME
    subject: str = HUMAN           # head maps: HUMAN / MONKEY / RAT / MOUSE / OTHER
    image: str | None = None       # OTHER: the picture the electrodes sit on (a file)
    image_width: float = 100.0     # OTHER: the picture's width in mm (it spans x 0 … width, y 0 … its height)

    @property
    def unit(self) -> str:
        return UNIT.get(self.kind, "µm")

    @classmethod
    def from_grid(cls, name: str, grid, **kw) -> "ChannelMap":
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

    def copy(self, **changes) -> "ChannelMap":
        new = copy.deepcopy(self)
        for k, v in changes.items():
            setattr(new, k, v)
        return new

    def fits(self, channels: list, names: list | None = None) -> bool:
        """At least one contact finds a data row (by channel id, or by name for a map matched by name)."""
        if self.match == BY_NAME:
            have = {electrode_key(n) for n in names or [] if electrode_key(n)}
            return bool(have & {electrode_key(c.name) for c in self.contacts})
        ids = {int(c) for c in channels if isinstance(c, (int, np.integer))}
        return bool(ids & set(self.channels))


_REF_SUFFIXES = ("-ref", "-le", "-ar", "-avg")


def electrode_key(name) -> str:
    """An electrode name as it is compared: case does not matter, and the "EEG " prefix and reference suffixes
    that recorders add ("EEG Fp1-REF", "Fp1-LE") are left out. "" for no name."""
    s = str(name or "").strip().lower()
    if s.startswith("eeg "):
        s = s[4:].strip()
    for suffix in _REF_SUFFIXES:
        if s.endswith(suffix):
            s = s[: -len(suffix)].strip()
    return s


def data_rows(cmap: ChannelMap, channels: list, names: list | None = None) -> list[int]:
    """Data row (index into `channels`) of each contact of the map, in contact order; -1 when it is not in the data.

    BY_CHANNEL: the contact's channel id (an automatic map numbers the data rows in order, text ids included).
    BY_NAME: the contact's name against `names` (the recording's channel names), see electrode_key."""
    if cmap.match == BY_NAME:
        index = {}
        for i, n in enumerate(names or []):
            index.setdefault(electrode_key(n), i)
        index.pop("", None)
        return [index.get(electrode_key(c.name), -1) for c in cmap.contacts]
    index = {int(c) - 1: i for i, c in enumerate(channels) if isinstance(c, (int, np.integer))}
    if cmap.origin == AUTO:
        index = {int(c) - 1 if isinstance(c, (int, np.integer)) else i: i for i, c in enumerate(channels)}
    return [index.get(c.channel - 1, -1) for c in cmap.contacts]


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


NIMS_32_8x4 = ChannelMap.from_grid("NIMS 32ch 8x4", np.array(
    [[26, 24, 23, 21],
     [27, 25, 22, 20],
     [29, 28, 19, 18],
     [31, 30, 17, 16],
     [6, 7, 8, 9],
     [4, 5, 10, 11],
     [2, 3, 12, 13],
     [0, 1, 14, 15]]))

MAPS = [NIMS_32_8x4]


def from_recording(channels: list, electrodes: dict | None, name: str = FROM_RECORDING, kind: str = PROBE,
                   names: list | None = None) -> ChannelMap | None:
    """The map the recording's file gives, matched by channel id (integer ids only). None when the file gives no
    positions of that kind for these channels.

    PROBE: the channels' probe positions (frame "probe", µm) as contacts, the grid made from the positions.
    HEAD:  the channels' head positions (frame "head", mm, x y z), each contact named after its channel (`names`)."""
    contacts = []
    for i, c in enumerate(channels):
        e = (electrodes or {}).get(str(c)) or {}
        if e.get("frame") != kind or "x" not in e or "y" not in e:
            continue
        if not isinstance(c, (int, np.integer)) or isinstance(c, bool):
            continue
        try:
            x, y, z = float(e["x"]), float(e["y"]), float(e.get("z") or 0.0)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            continue
        label = str(names[i]) if names is not None and i < len(names) and names[i] else ""
        contacts.append(Contact(int(c), 0, 0, x, y, z if kind == HEAD else 0.0, label))
    if not contacts:
        return None
    if kind == HEAD:
        return ChannelMap(name, contacts, contact_size=6.0, origin=RECORDING, kind=HEAD)
    rows, cols = grid_from_positions(contacts)
    xs = sorted({c.x for c in contacts})
    ys = sorted({c.y for c in contacts})
    def step(v):
        d = [b - a for a, b in zip(v, v[1:]) if b - a > 1e-9]
        return float(min(d)) if d else 50.0
    return ChannelMap(name, contacts, rows=rows, cols=cols, pitch_x=step(xs), pitch_y=step(ys), origin=RECORDING)


def auto_map(channels: list) -> ChannelMap:
    """Row-major grid of the given channels, for recordings without a known probe."""
    n = len(channels)
    cols = max(1, int(math.ceil(math.sqrt(n))))
    rows = max(1, int(math.ceil(n / cols)))
    grid = np.full(rows * cols, -1)
    grid[:n] = [int(c) - 1 if isinstance(c, (int, np.integer)) else i for i, c in enumerate(channels)]
    return ChannelMap.from_grid(f"Auto {rows}x{cols}", grid.reshape(rows, cols), origin=AUTO)


def maps_for(channels: list, extra: list | None = None, names: list | None = None,
             kinds: tuple = (PROBE,)) -> list[ChannelMap]:
    """Maps of these kinds that place at least one of these channels (`extra` first, then the built-in ones),
    then the automatic one (a probe grid). Names already listed are not repeated (a project copy wins)."""
    out, seen = [], set()
    for lay in list(extra or []) + MAPS:
        if lay.kind in kinds and lay.name not in seen and lay.fits(channels, names):
            seen.add(lay.name)
            out.append(lay)
    return out + ([auto_map(channels)] if PROBE in kinds else [])


HEAD_RADIUS = 95.0     # mm, when a head map gives nothing to measure it by


def top_view(cmap: ChannelMap) -> tuple[np.ndarray, float]:
    """A head map seen from above: ((n, 2) mm positions in contact order, radius of the head circle in mm).

    Azimuthal equidistant projection around the vertex (+z) with the centre at the origin of the map's frame,
    like MNE's topomaps: the angle down from the vertex becomes the distance from the middle, and the head circle
    is the equator (90°), the level of the nasion, the ears and the inion (Fpz, T7, Oz, T8 of an idealized 10-20
    montage are 18° above it, at 0.8 of the radius). Electrodes below it lie outside.
    The radius is the electrodes' median distance from the centre. A flat map (every z = 0) and the flat subjects
    (rat, mouse: ML / AP; other: x / y on the picture) are shown as they are; the radius is then their reach."""
    xyz = np.array([[c.x, c.y, c.z] for c in cmap.contacts], float).reshape(-1, 3)
    if not len(xyz):
        return np.zeros((0, 2)), HEAD_RADIUS
    if cmap.subject in FLAT or np.allclose(xyz[:, 2], 0.0):
        r = float(np.max(np.hypot(xyz[:, 0], xyz[:, 1]))) or HEAD_RADIUS
        return xyz[:, :2].copy(), r
    dist = np.linalg.norm(xyz, axis=1)
    radius = float(np.median(dist[dist > 0])) if (dist > 0).any() else HEAD_RADIUS
    polar = np.arccos(np.clip(xyz[:, 2] / np.where(dist > 0, dist, 1.0), -1.0, 1.0))   # 0 at the vertex
    azimuth = np.arctan2(xyz[:, 1], xyz[:, 0])
    reach = polar / (np.pi / 2) * radius
    return np.column_stack([reach * np.cos(azimuth), reach * np.sin(azimuth)]), radius


def row_grid(layout: ChannelMap, channels: list) -> np.ndarray:
    """The probe map's grid translated to data rows of `channels` (-1 where a channel is absent)."""
    index = {int(c) - 1: i for i, c in enumerate(channels) if isinstance(c, (int, np.integer))}
    if layout.origin == AUTO:
        index = {int(c) - 1 if isinstance(c, (int, np.integer)) else i: i for i, c in enumerate(channels)}
    return np.vectorize(lambda g: index.get(int(g), -1))(layout.grid)
