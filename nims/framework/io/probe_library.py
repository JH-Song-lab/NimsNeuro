"""Where probe layouts are kept, and the list every view offers.

    project   <project>/probes/*.json        travels with the project folder
    library   %LOCALAPPDATA%/NIMS Neuro/probes (or $NIMS_PROBE_DIR)   offered in every project
    built-in  nims/framework/datatype/probe.py LAYOUTS     (NIMS 32ch 8x4)

available(ws_path) lists them in that order; a name that appears twice is taken from the first place
(a project copy of a library layout wins).
"""
from __future__ import annotations

import glob
import os
import sys

from nims.framework.datatype.probe import BUILT_IN, LAYOUTS, LIBRARY, PROJECT, ProbeLayout
from nims.framework.graph import project

from . import probe_files

ENV = "NIMS_PROBE_DIR"


def library_dir(make: bool = True) -> str:
    d = os.environ.get(ENV)
    if not d:
        if sys.platform == "win32":
            d = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "NIMS Neuro", "probes")
        else:
            d = os.path.join(os.path.expanduser("~"), ".local", "share", "nims-neuro", "probes")
    if make:
        os.makedirs(d, exist_ok=True)
    return d


def project_dir(ws_path: str | None, make: bool = False) -> str | None:
    return project.subfolder(ws_path, project.PROBES, make=make)


def read_folder(folder: str | None, origin: str) -> list[ProbeLayout]:
    out = []
    if not folder or not os.path.isdir(folder):
        return out
    for path in sorted(glob.glob(os.path.join(glob.escape(folder), "*.json"))):
        try:
            lays = probe_files.read(path)
        except Exception:   # a broken or foreign .json in the folder is skipped
            continue
        for lay in lays:
            lay.origin = origin
            out.append(lay)
    return out


def available(ws_path: str | None) -> list[ProbeLayout]:
    """Project layouts, then the library, then the built-in ones (first of each name)."""
    out, seen = [], set()
    for lay in (read_folder(project_dir(ws_path), PROJECT) + read_folder(library_dir(make=False), LIBRARY)
                + [l.copy() for l in LAYOUTS]):
        if lay.name not in seen:
            seen.add(lay.name)
            out.append(lay)
    return out


def file_for(folder: str, name: str) -> str:
    return os.path.join(folder, project_safe(name) + ".json")


def project_safe(name: str) -> str:
    import re
    return re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", name).strip(" .") or "probe"


__all__ = ["available", "file_for", "library_dir", "project_dir", "read_folder", "BUILT_IN", "LIBRARY", "PROJECT"]
