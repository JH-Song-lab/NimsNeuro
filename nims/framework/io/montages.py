"""Head maps from EEG montages: MNE's standard montages (built-in maps) and montage files.

    standard_maps()        the standard montages below as built-in head maps (matched by electrode name)
    read_montage(path)     a montage file MNE reads (.elc .sfp .loc .locs .eloc .csd .elp .hpts .bvef .tsv .csv .xyz)

Positions are mm in the montage's own frame (x right, y front, z up). MNE is imported only when a map is asked for;
without it (or with a version that lacks a montage) the list is shorter, never an error.
"""
from __future__ import annotations

import functools
import os

import numpy as np

from nims.framework.datatype.channel_map import BUILT_IN, BY_NAME, HEAD, ChannelMap, Contact

# shown name -> MNE montage name
STANDARD = {
    "Standard 10-20": "spherical_1020",
    "Standard 10-10": "spherical_1010",
    "Standard 10-05": "spherical_1005",
    "BioSemi 32": "biosemi32",
    "BioSemi 64": "biosemi64",
    "BioSemi 128": "biosemi128",
    "EasyCap M1": "easycap-M1",
    "GSN HydroCel 129": "GSN-HydroCel-129",
}
FILE_EXTENSIONS = (".elc", ".sfp", ".loc", ".locs", ".eloc", ".csd", ".elp", ".hpts", ".bvef", ".tsv", ".csv", ".xyz")


def from_montage(montage, name: str, origin: str = BUILT_IN) -> ChannelMap:
    """A head map of an MNE DigMontage: one contact per named electrode (channel = its place in the montage)."""
    pos = montage.get_positions()["ch_pos"]
    contacts = []
    for i, (label, p) in enumerate(pos.items()):
        p = np.asarray(p, float) * 1000.0
        if p.shape != (3,) or not np.all(np.isfinite(p)):
            continue
        contacts.append(Contact(i + 1, 0, 0, float(p[0]), float(p[1]), float(p[2]), str(label)))
    return ChannelMap(name, contacts, contact_size=6.0, origin=origin, kind=HEAD, match=BY_NAME)


@functools.lru_cache(maxsize=None)
def _standard(name: str) -> ChannelMap | None:
    try:
        import mne
        montage = mne.channels.make_standard_montage(STANDARD[name])
    except Exception:   # no MNE, or this MNE has no such montage
        return None
    return from_montage(montage, name)


def standard_maps() -> list[ChannelMap]:
    """The standard montages as built-in head maps (copies: changing one never changes the list)."""
    return [m.copy() for m in (_standard(n) for n in STANDARD) if m is not None]


def read_montage(path: str) -> ChannelMap:
    """A montage file as a head map matched by electrode name."""
    import mne
    montage = mne.channels.read_custom_montage(path)
    cmap = from_montage(montage, os.path.splitext(os.path.basename(path))[0])
    if not cmap.contacts:
        raise ValueError("The file has no electrode positions.")
    cmap.path = path
    return cmap


__all__ = ["FILE_EXTENSIONS", "STANDARD", "from_montage", "read_montage", "standard_maps"]
