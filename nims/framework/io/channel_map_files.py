"""Channel map files.

    .json   probeinterface format (SpikeInterface, Kilosort 4, Phy all read it). This is how NIMS saves
            channel maps: contact positions, shapes, contact ids = channel ids, device channel
            indices = channel id - 1.
            Probe maps: 2D, µm. The grid cells and pitch are kept as NIMS annotations, so a file
            written elsewhere (no grid) gets its grid from the positions.
            Head maps: 3D, mm (annotation nims_kind "head"); electrode names and how contacts are matched
            (nims_match) are NIMS annotations too. A file in mm or m is read as a head map.
    .mat    Kilosort channel map (chanMap, xcoords, ycoords, kcoords, connected, name): probe maps, read and write.
    EEG montage files (.elc, .sfp, .locs, .bvef, … see montages.py): read as head maps matched by electrode name.

The probeinterface library is not needed; the JSON is written directly.
"""
from __future__ import annotations

import json
import os
import shutil

import numpy as np

from nims.framework.datatype.channel_map import (BY_CHANNEL, BY_NAME, HEAD, HUMAN, OTHER, PROBE, SUBJECTS, ChannelMap,
                                                 Contact, grid_from_positions)

from . import montages

PROBEINTERFACE_VERSION = "0.2.24"
EXTENSIONS = (".json", ".mat")                       # written
READ_EXTENSIONS = EXTENSIONS + montages.FILE_EXTENSIONS
_TO_MM = {"mm": 1.0, "m": 1000.0, "um": 0.001}


# probeinterface JSON -----------------------------------------------------------------------------------
def to_probeinterface(layout: ChannelMap) -> dict:
    cs = layout.contacts
    if layout.contact_shape == "square":
        params = [{"width": float(layout.contact_size)} for _ in cs]
    else:
        params = [{"radius": float(layout.contact_size) / 2} for _ in cs]
    if layout.kind == HEAD:
        return {"specification": "probeinterface", "version": PROBEINTERFACE_VERSION, "probes": [{
            "ndim": 3,
            "si_units": "mm",
            "annotations": {"name": layout.name, "manufacturer": "", "nims_kind": HEAD, "nims_match": layout.match,
                            "nims_subject": layout.subject,
                            **({"nims_image": os.path.basename(layout.image), "nims_image_width": layout.image_width}
                               if layout.subject == OTHER and layout.image else {})},
            "contact_annotations": {"nims_name": [c.name for c in cs]},
            "contact_positions": [[float(c.x), float(c.y), float(c.z)] for c in cs],
            "contact_plane_axes": [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] for _ in cs],
            "contact_shapes": [layout.contact_shape for _ in cs],
            "contact_shape_params": params,
            "contact_ids": [str(c.channel) for c in cs],
            "shank_ids": ["" for _ in cs],
            "device_channel_indices": [int(c.channel) - 1 for c in cs],
        }]}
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
        units = str(p.get("si_units") or "um")
        if ann.get("nims_kind") == HEAD or units in ("mm", "m"):
            out.append(_head_map(title, pos * _TO_MM.get(units, 1.0), ids, dev, ann, cann, shapes, sp))
            continue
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


def _head_map(title, pos, ids, dev, ann, cann, shapes, sp) -> ChannelMap:
    """A head map of a probeinterface probe (positions already in mm; a 2D file gets z = 0)."""
    names = cann.get("nims_name") or []
    if len(names) != len(pos):
        names = [""] * len(pos)
    contacts = [Contact(_channel(ids, dev, i), 0, 0, float(pos[i, 0]), float(pos[i, 1]) if pos.shape[1] > 1 else 0.0,
                        float(pos[i, 2]) if pos.shape[1] > 2 else 0.0, str(names[i] or "")) for i in range(len(pos))]
    size = float(sp.get("radius", 0)) * 2 or float(sp.get("width", 0)) or 6.0
    match = BY_NAME if ann.get("nims_match") == BY_NAME and all(c.name for c in contacts) else BY_CHANNEL
    subject = ann.get("nims_subject") if ann.get("nims_subject") in SUBJECTS else HUMAN
    return ChannelMap(title, contacts, contact_size=size, kind=HEAD, match=match, subject=subject,
                      image=ann.get("nims_image") or None, image_width=float(ann.get("nims_image_width") or 100.0),
                      contact_shape="square" if shapes[0] in ("square", "rect") else "circle")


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
    if layout.kind != PROBE:
        raise ValueError("A Kilosort channel map holds a probe; save a head map as .json.")
    cs = sorted(layout.contacts, key=lambda c: c.channel)
    chan = np.array([c.channel for c in cs], float)
    savemat(path, {"chanMap": chan, "chanMap0ind": chan - 1, "xcoords": np.array([c.x for c in cs], float),
                   "ycoords": np.array([c.y for c in cs], float), "kcoords": np.ones(len(cs)),
                   "connected": np.ones(len(cs), dtype=bool), "name": layout.name, "fs": 0.0})
    return path


# files --------------------------------------------------------------------------------------------------
def read(path: str) -> list[ChannelMap]:
    """Maps in a .json (probeinterface), .mat (Kilosort) or EEG montage file; each remembers its path."""
    if path.lower().endswith(".mat"):
        lays = [read_kilosort_mat(path)]
    elif path.lower().endswith(montages.FILE_EXTENSIONS):
        lays = [montages.read_montage(path)]
    else:
        with open(path, encoding="utf-8") as f:
            lays = from_probeinterface(json.load(f), os.path.splitext(os.path.basename(path))[0])
    for lay in lays:
        lay.path = path
        if lay.image:     # the picture sits next to the file
            lay.image = os.path.join(os.path.dirname(os.path.abspath(path)), os.path.basename(lay.image))
    return lays


def picture_for(json_path: str, image: str) -> str:
    """Where the picture of a map saved as `json_path` is kept: next to it, with the same name."""
    return os.path.splitext(json_path)[0] + os.path.splitext(image)[1].lower()


def write(layout: ChannelMap, path: str) -> str:
    """probeinterface JSON (.json) or Kilosort channel map (.mat), chosen by the extension. A map on a picture
    (subject OTHER) gets its picture copied next to the .json under the same name."""
    if path.lower().endswith(".mat"):
        return write_kilosort_mat(layout, path)
    if layout.kind == HEAD and layout.subject == OTHER and layout.image:
        if not os.path.isfile(layout.image):
            raise FileNotFoundError(f"The picture {layout.image} is missing.")
        pic = picture_for(path, layout.image)
        if os.path.normcase(os.path.abspath(pic)) != os.path.normcase(os.path.abspath(layout.image)):
            shutil.copyfile(layout.image, pic)
        layout = layout.copy(image=pic)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(to_probeinterface(layout), f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)
    return path
