"""Channel map files.

    .json   probeinterface format (SpikeInterface, Kilosort 4, Phy all read it). This is how NIMS saves
            channel maps: contact positions in µm, shapes, contact ids = channel ids, device channel
            indices = channel id - 1. The grid cells and pitch are kept as NIMS annotations, so a file
            written elsewhere (no grid) gets its grid from the positions.
    .mat    Kilosort channel map (chanMap, xcoords, ycoords, kcoords, connected, name): read and write.

The probeinterface library is not needed; the JSON is written directly.
"""
from __future__ import annotations

import json
import os

import numpy as np

from nims.framework.datatype.channel_map import Contact, ChannelMap, grid_from_positions

PROBEINTERFACE_VERSION = "0.2.24"
EXTENSIONS = (".json", ".mat")


# probeinterface JSON -----------------------------------------------------------------------------------
def to_probeinterface(layout: ChannelMap) -> dict:
    cs = layout.contacts
    if layout.contact_shape == "square":
        params = [{"width": float(layout.contact_size)} for _ in cs]
    else:
        params = [{"radius": float(layout.contact_size) / 2} for _ in cs]
    probe = {
        "ndim": 2,
        "si_units": "um",
        "annotations": {"name": layout.name, "manufacturer": "",
                        "nims_rows": layout.rows, "nims_cols": layout.cols,
                        "nims_pitch": [layout.pitch_x, layout.pitch_y]},
        "contact_annotations": {"nims_row": [c.row for c in cs], "nims_col": [c.col for c in cs]},
        "contact_positions": [[float(c.x), float(c.y)] for c in cs],
        "contact_plane_axes": [[[1.0, 0.0], [0.0, 1.0]] for _ in cs],
        "contact_shapes": [layout.contact_shape for _ in cs],
        "contact_shape_params": params,
        "contact_ids": [str(c.channel) for c in cs],
        "shank_ids": ["" for _ in cs],
        "device_channel_indices": [int(c.channel) - 1 for c in cs],
    }
    if cs:
        pad = layout.contact_size * 1.5
        x0, x1 = min(c.x for c in cs) - pad, max(c.x for c in cs) + pad
        y0, y1 = min(c.y for c in cs) - pad, max(c.y for c in cs) + pad
        probe["probe_planar_contour"] = [[x0, y1], [x0, y0], [x1, y0], [x1, y1]]
    return {"specification": "probeinterface", "version": PROBEINTERFACE_VERSION, "probes": [probe]}


def _channel(ids, dev, i) -> int:
    """Channel id of contact i: the device channel index + 1, else a numeric contact id, else i + 1."""
    if dev is not None and i < len(dev) and dev[i] is not None and int(dev[i]) >= 0:
        return int(dev[i]) + 1
    try:
        return int(str(ids[i]).strip().lstrip("ech"))
    except (TypeError, ValueError, IndexError):
        return i + 1


def from_probeinterface(d: dict, name: str = "") -> list[ChannelMap]:
    """Every probe of a probeinterface dict (several probes / shanks → several layouts)."""
    if d.get("specification") != "probeinterface":
        raise ValueError("Not a probeinterface file.")
    out = []
    probes = d.get("probes") or []
    for k, p in enumerate(probes):
        pos = np.asarray(p.get("contact_positions") or [], float).reshape(-1, p.get("ndim", 2))
        ids = p.get("contact_ids") or [""] * len(pos)
        dev = p.get("device_channel_indices")
        ann = p.get("annotations") or {}
        cann = p.get("contact_annotations") or {}
        shapes = p.get("contact_shapes") or ["circle"]
        sp = (p.get("contact_shape_params") or [{}])[0] or {}
        size = float(sp.get("radius", 0)) * 2 or float(sp.get("width", 0)) or 15.0
        title = ann.get("name") or ann.get("model_name") or name or "Probe"
        if len(probes) > 1:
            title = f"{title} #{k + 1}"
        contacts = [Contact(_channel(ids, dev, i), 0, 0, float(pos[i, 0]), float(pos[i, 1] if pos.shape[1] > 1 else 0))
                    for i in range(len(pos))]
        lay = ChannelMap(title, contacts, contact_size=size,
                          contact_shape="square" if shapes[0] in ("square", "rect") else "circle")
        if "nims_row" in cann and "nims_col" in cann and len(cann["nims_row"]) == len(contacts):
            for c, r, col in zip(contacts, cann["nims_row"], cann["nims_col"]):
                c.row, c.col = int(r), int(col)
            lay.rows = int(ann.get("nims_rows") or max(c.row for c in contacts) + 1)
            lay.cols = int(ann.get("nims_cols") or max(c.col for c in contacts) + 1)
            lay.pitch_x, lay.pitch_y = (float(v) for v in (ann.get("nims_pitch") or (50.0, 50.0)))
        else:
            lay.rows, lay.cols = grid_from_positions(contacts)
            lay.pitch_x, lay.pitch_y = _pitches(contacts)
        lay.contacts.sort(key=lambda c: (c.row, c.col))
        out.append(lay)
    return out


def _pitches(contacts) -> tuple[float, float]:
    def step(v):
        d = np.diff(np.unique(np.round(v, 6)))
        d = d[d > 0]
        return float(d.min()) if len(d) else 50.0
    return step([c.x for c in contacts]), step([c.y for c in contacts])


# Kilosort channel map (.mat) ---------------------------------------------------------------------------
def read_kilosort_mat(path: str) -> ChannelMap:
    from scipy.io import loadmat
    m = loadmat(path, squeeze_me=True)
    chan = np.atleast_1d(m.get("chanMap", m.get("chanMap0ind", np.array([])) + 1)).astype(int)
    x = np.atleast_1d(m.get("xcoords", np.zeros(len(chan)))).astype(float)
    y = np.atleast_1d(m.get("ycoords", np.zeros(len(chan)))).astype(float)
    connected = np.atleast_1d(m.get("connected", np.ones(len(chan)))).astype(bool)
    name = str(m.get("name", "") or os.path.splitext(os.path.basename(path))[0])
    contacts = [Contact(int(c), 0, 0, float(a), float(b)) for c, a, b, ok in zip(chan, x, y, connected) if ok]
    lay = ChannelMap(name, contacts)
    lay.rows, lay.cols = grid_from_positions(contacts)
    lay.pitch_x, lay.pitch_y = _pitches(contacts)
    lay.contacts.sort(key=lambda c: (c.row, c.col))
    return lay


def write_kilosort_mat(layout: ChannelMap, path: str) -> str:
    from scipy.io import savemat
    cs = sorted(layout.contacts, key=lambda c: c.channel)
    chan = np.array([c.channel for c in cs], float)
    savemat(path, {"chanMap": chan, "chanMap0ind": chan - 1, "xcoords": np.array([c.x for c in cs], float),
                   "ycoords": np.array([c.y for c in cs], float), "kcoords": np.ones(len(cs)),
                   "connected": np.ones(len(cs), dtype=bool), "name": layout.name, "fs": 0.0})
    return path


# files --------------------------------------------------------------------------------------------------
def read(path: str) -> list[ChannelMap]:
    """Layouts in a .json (probeinterface) or .mat (Kilosort) file; each remembers its path."""
    if path.lower().endswith(".mat"):
        lays = [read_kilosort_mat(path)]
    else:
        with open(path, encoding="utf-8") as f:
            lays = from_probeinterface(json.load(f), os.path.splitext(os.path.basename(path))[0])
    for lay in lays:
        lay.path = path
    return lays


def write(layout: ChannelMap, path: str) -> str:
    """probeinterface JSON (.json) or Kilosort channel map (.mat), chosen by the extension."""
    if path.lower().endswith(".mat"):
        return write_kilosort_mat(layout, path)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(to_probeinterface(layout), f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)
    return path
