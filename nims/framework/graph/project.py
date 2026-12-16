"""Project folders: a workspace lives in its own folder, next to everything it produces.

    Rabbit_week2/
      Rabbit_week2.nimsws     the workspace (graph, parameters, paths)
      results/                Save blocks: only a file name is asked, the file goes here
      figures/                exported figures
      channel_maps/           channel maps made for this project
      modules/                this project's own blocks (optional, made by the user: framework/core/user_modules.py)

Saving a new workspace creates the whole folder (create()). Opening accepts the folder or the
.nimsws inside it (find_workspace()). A workspace saved before projects existed is opened as is:
the folder it sits in counts as its project folder.

Names that are already taken are numbered instead of asking: "Rabbit_week2 (2)", "spikes (3).npz".
"""
from __future__ import annotations

import glob
import os
import re

from .serialize import WS_EXT

RESULTS, FIGURES, CHANNEL_MAPS = "results", "figures", "channel_maps"
SUBFOLDERS = (RESULTS, FIGURES, CHANNEL_MAPS)
MODULES = "modules"   # not made by create(): most projects have no modules of their own

_BAD_CHARS = re.compile(r'[\\/:*?"<>|\x00-\x1f]')
_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


def name_error(name: str) -> str:
    """Why `name` cannot be a file / folder name ("" when it can)."""
    if not name.strip():
        return "Enter a name."
    if _BAD_CHARS.search(name):
        return 'A name cannot contain \\ / : * ? " < > |'
    if name != name.rstrip(" ."):
        return "A name cannot end with a space or a dot."
    if name.split(".")[0].upper() in _RESERVED:
        return f"“{name}” is reserved by Windows."
    return ""


def numbered(name: str, taken) -> str:
    """`name`, else "name (2)", "name (3)" … — the first one for which taken(candidate) is False."""
    if not taken(name):
        return name
    base = re.sub(r" \(\d+\)$", "", name)
    i = 2
    while taken(f"{base} ({i})"):
        i += 1
    return f"{base} ({i})"


def free_folder_name(parent: str, name: str) -> str:
    return numbered(name, lambda n: os.path.exists(os.path.join(parent, n)))


def free_file_path(path: str, also_taken=()) -> str:
    """`path`, or the same name numbered before the extension when the file exists (or is in `also_taken`)."""
    folder, base = os.path.split(path)
    stem, ext = os.path.splitext(base)
    taken = {os.path.normcase(os.path.normpath(p)) for p in also_taken}

    def used(s):
        p = os.path.join(folder, s + ext)
        return os.path.exists(p) or os.path.normcase(os.path.normpath(p)) in taken
    return os.path.join(folder, numbered(stem, used) + ext)


def create(parent: str, name: str) -> str:
    """Make the project folder `parent/name` (numbered when taken) with its subfolders.

    Returns the path of the workspace file to write (the file itself is written by Workspace.save)."""
    err = name_error(name)
    if err:
        raise ValueError(err)
    folder = os.path.join(parent, free_folder_name(parent, name))
    os.makedirs(folder)
    for sub in SUBFOLDERS:
        os.makedirs(os.path.join(folder, sub), exist_ok=True)
    return os.path.join(folder, os.path.basename(folder) + WS_EXT)


def find_workspace(path: str) -> str | None:
    """The workspace file for `path`: the file itself, or the .nimsws inside a project folder
    (the one named like the folder, else the only one, else the newest). None when there is none."""
    if os.path.isfile(path):
        return path if path.lower().endswith(WS_EXT) else None
    if not os.path.isdir(path):
        return None
    own = os.path.join(path, os.path.basename(os.path.normpath(path)) + WS_EXT)
    if os.path.isfile(own):
        return own
    found = glob.glob(os.path.join(glob.escape(path), "*" + WS_EXT))
    return max(found, key=os.path.getmtime) if found else None


def project_dir(ws_path: str | None) -> str | None:
    return os.path.dirname(os.path.abspath(ws_path)) if ws_path else None


def modules_dir(ws_path: str | None) -> str | None:
    """The project's modules folder (it may not exist); None while unsaved."""
    return subfolder(ws_path, MODULES, make=False)


def subfolder(ws_path: str | None, kind: str, make: bool = True) -> str | None:
    """`results` / `figures` / `channel_maps` folder of the project (created on first use); None while unsaved."""
    root = project_dir(ws_path)
    if root is None:
        return None
    d = os.path.join(root, kind)
    if make:
        os.makedirs(d, exist_ok=True)
    return d
