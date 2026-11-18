"""File names of a Save block inside a For-each frame — one file per recording — built from plain choices, so the
user never types a template (Qt-free; the Save dialog's per-file part is nims/framework/gui/dialogs/per_file_name.py).

A per-file name is: where + the recording's name + an ending, e.g.

    results folder / rec01_filtered.nwb          RESULTS,  ending "_filtered"
    next to each recording / rec01_filtered.nwb  NEXT_TO   (the recording's own folder)
    D:/out / rec01_filtered.nwb                  FOLDER,   folder "D:/out"
    … / rec01 / filtered.nwb                     a folder per recording (the ending is then the file name)

It is stored as the block's path template (placeholders of nims/framework/graph/nodes/foreach_node.py):
    build(...)            -> "D:/proj/results/{name}_filtered"   (the writer adds the extension)
    parse(template, ...)  -> PerFileName, or None for a template written some other way (kept as it is)
    to_per_file(path)     a fixed path -> its per-file form, for a Save block moved into a frame:
                          "D:/proj/results/filtered.nwb" -> "D:/proj/results/{name}_filtered.nwb"
    to_fixed(template)    the other way, for a Save block moved out of a frame
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from .nodes.foreach_node import has_placeholder

RESULTS, NEXT_TO, FOLDER = "results", "next to", "folder"
NAME, FOLDER_VAR = "{name}", "{folder}"
DEFAULT_ENDING = "_result"


@dataclass
class PerFileName:
    where: str = RESULTS              # RESULTS / NEXT_TO / FOLDER
    folder: str = ""                  # FOLDER only
    ending: str = DEFAULT_ENDING      # after the recording's name (or the file name in its own folder)
    own_folder: bool = False          # a folder per recording: <where>/<recording>/<ending>.ext


def _norm(p: str) -> str:
    return os.path.normcase(os.path.normpath(p)) if p else ""


def file_part(ending: str) -> str:
    """The ending as a file name of its own (a folder per recording): leading _ - . and spaces dropped."""
    return ending.strip().lstrip("_-. ") or "result"


def base_dir(n: PerFileName, results_dir: str | None) -> str:
    if n.where == NEXT_TO:
        return FOLDER_VAR
    if n.where == FOLDER:
        return n.folder
    return results_dir or ""


def build(n: PerFileName, results_dir: str | None) -> str:
    """The path template ("" when the folder is not known yet, e.g. no results folder before saving)."""
    base = base_dir(n, results_dir)
    if not base:
        return ""
    if n.own_folder:
        return os.path.join(base, NAME, file_part(n.ending))
    return os.path.join(base, NAME + n.ending.strip())


def example(n: PerFileName, recording: str, results_dir: str | None, extension: str = "") -> str:
    """Where the file of `recording` goes, as a readable path."""
    t = build(n, results_dir)
    if not t:
        return ""
    stem = os.path.splitext(os.path.basename(os.path.normpath(recording)))[0]
    path = t.replace(NAME, stem).replace(FOLDER_VAR, os.path.dirname(os.path.abspath(recording)))
    return os.path.normpath(path + (f".{extension}" if extension and not path.lower().endswith(f".{extension}")
                                    else ""))


def _strip_ext(base: str) -> str:
    from nims.framework.io.writer_registry import known_extensions
    root, ext = os.path.splitext(base)
    return root if ext.lower().lstrip(".") in known_extensions() else base


def parse(template: str, results_dir: str | None) -> PerFileName | None:
    """The choices behind a template made by build() (None for any other template)."""
    if not template:
        return None
    t = template.replace("\\", "/")
    folder, base = t.rsplit("/", 1) if "/" in t else ("", t)
    base = _strip_ext(base)
    own = False
    if NAME not in base and (folder.endswith("/" + NAME) or folder == NAME):
        own = True
        folder = folder[: -len(NAME)].rstrip("/")
        if "{" in base:
            return None
        ending = base
    elif base.startswith(NAME) and "{" not in base[len(NAME):]:
        ending = base[len(NAME):]
    else:
        return None
    if "{" in folder.replace(FOLDER_VAR, ""):
        return None
    if folder in ("", FOLDER_VAR):
        where, chosen = NEXT_TO, ""
    elif FOLDER_VAR in folder:
        return None
    elif results_dir and _norm(folder) == _norm(results_dir):
        where, chosen = RESULTS, ""
    else:
        where, chosen = FOLDER, os.path.normpath(folder)
    return PerFileName(where=where, folder=chosen, ending=ending, own_folder=own)


def to_per_file(path: str) -> str:
    """A fixed Save path made per-file: the recording's name in front of the file name."""
    if not path or has_placeholder(path):
        return path
    folder, base = os.path.split(path)
    return os.path.join(folder, f"{NAME}_{base}")


def to_fixed(template: str) -> str:
    """A per-file template made one fixed path (the recording's name dropped); "" when it lives next to the
    recordings (there is no one folder to put it in)."""
    if not template or not has_placeholder(template):
        return template
    if FOLDER_VAR in template:
        return ""
    t = template.replace(f"{NAME}_", "").replace(f"_{NAME}", "").replace(NAME, "")
    folder, base = os.path.split(os.path.normpath(t))
    if not base or has_placeholder(t):
        return ""
    return os.path.join(folder, base)
