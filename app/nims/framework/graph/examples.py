"""Example workspaces made by the user: Help ▸ Examples lists them, Workspace ▸ Save ▾ ▸ Save as example… makes one.

    NimsNeuro/app/examples/           next to nims/ (or $NIMS_EXAMPLES_DIR); shipped with every copy of NIMS
      Spike sorting/                  one example = one project folder
        Spike sorting.nimsws          marked "locked"
        data/                         the recordings it uses (copied here when it was saved as an example)
        modules/                      the project's own modules, if it used some

Saving as an example copies every file the workspace links (data blocks, a For-each frame's files, its Save
blocks' files) that lies outside the example folder into it, so the example opens on any PC: paths are stored
relative to the folder. Saving under the name of an existing example replaces it (the app asks first).

Locked: a workspace whose file says "locked" never changes by itself. Opening it gives an untitled copy (Save as…
keeps it as a project of one's own); the example changes only when it is saved as an example again.
"""
from __future__ import annotations

import json
import os
import shutil

from .nodes.foreach_node import expand_pattern
from .package import companions
from .project import find_workspace, name_error
from .serialize import WS_EXT, WS_FORMAT, WS_VERSION, Workspace, map_paths, relativize

ENV = "NIMS_EXAMPLES_DIR"
DATA, RESULTS, MODULES = "data", "results", "modules"


def examples_dir() -> str:
    d = os.environ.get(ENV)
    if d:
        return d
    import nims
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(nims.__file__))), "examples")


def list_examples(folder: str | None = None) -> list[tuple[str, str]]:
    """[(name, workspace file)] of the example folders, by name."""
    root = folder or examples_dir()
    out = []
    if os.path.isdir(root):
        for name in sorted(os.listdir(root), key=str.lower):
            path = os.path.join(root, name)
            unfinished = name.endswith((".saving", ".old"))   # left by a save that was cut off
            ws = find_workspace(path) if os.path.isdir(path) and not name.startswith((".", "_")) \
                and not unfinished else None
            if ws:
                out.append((name, ws))
    return out


def example_path(name: str, folder: str | None = None) -> str:
    """Workspace file an example of this name has (or will have)."""
    return os.path.join(folder or examples_dir(), name, name + WS_EXT)


def exists(name: str, folder: str | None = None) -> bool:
    return os.path.isdir(os.path.join(folder or examples_dir(), name))


def _inside(path: str, folder: str) -> bool:
    try:
        return os.path.commonpath([os.path.normcase(os.path.abspath(path)),
                                   os.path.normcase(os.path.abspath(folder))]) == os.path.normcase(
            os.path.abspath(folder))
    except ValueError:   # another drive
        return False


class _Copier:
    """Copies linked files into the example folder (once each, names kept unique)."""

    def __init__(self, folder: str):
        self.folder = folder
        self.mapping: dict[str, str] = {}
        self.files = 0
        self.bytes = 0

    def _free(self, sub: str, base: str) -> str:
        stem, ext = os.path.splitext(base)
        target, k = os.path.join(self.folder, sub, base), 1
        while os.path.exists(target):
            target, k = os.path.join(self.folder, sub, f"{stem}_{k}{ext}"), k + 1
        return target

    def copy(self, path: str, sub: str = DATA, own_folder: bool = False) -> str:
        """Where `path` is in the example (copied there when it lies outside). A file with companions goes into a
        folder of its own (so are all files with own_folder: a For each pattern then has one folder level)."""
        src = os.path.normpath(path)
        if _inside(src, self.folder) or not os.path.exists(src):
            return src
        if src in self.mapping:
            return self.mapping[src]
        base = os.path.basename(src) or "data"
        if os.path.isdir(src):
            target = self._free(sub, base)
            shutil.copytree(src, target)
            for root, _, files in os.walk(target):
                for fn in files:
                    self._count(os.path.join(root, fn))
        else:
            comps = companions(src)
            if comps or own_folder:   # its own folder, so the companions keep their names next to it
                stem = os.path.splitext(base)[0]
                own = self._free(sub, stem)
                os.makedirs(own)
                target = os.path.join(own, base)
            else:
                target = self._free(sub, base)
                os.makedirs(os.path.dirname(target), exist_ok=True)
            shutil.copy2(src, target)
            self._count(target)
            for comp in comps:
                shutil.copy2(comp, os.path.join(os.path.dirname(target), os.path.basename(comp)))
                self._count(os.path.join(os.path.dirname(target), os.path.basename(comp)))
        self.mapping[src] = target
        return target

    def _count(self, path: str):
        self.files += 1
        self.bytes += os.path.getsize(path)


def save_as_example(ws: Workspace, name: str, folder: str | None = None, modules_dir: str | None = None) -> dict:
    """Write `ws` as the locked example `name` (replacing one of that name). Linked files outside the example
    folder are copied into it; `modules_dir`: the project's own modules, copied along.
    Returns {"path": workspace file, "files": files copied, "bytes": their size}."""
    err = name_error(name)
    if err:
        raise ValueError(err)
    from nims.framework.core import code_approval
    waiting = code_approval.unapproved(ws.graph.iter_all())
    if waiting:   # examples count as the app's own code (approved when opened): never someone else's unread code
        raise ValueError(f"{len(waiting)} Python block(s) hold code not approved on this PC "
                         f"({', '.join(sorted({n.title for n in waiting}))}). Open each one, read the code and "
                         f"approve it before saving the workspace as an example.")
    from nims.framework.core import user_modules
    modules_waiting = user_modules.unapproved_files(modules_dir)
    if modules_waiting:   # the same for the project's module files (an example's modules load without asking)
        raise ValueError(f"{len(modules_waiting)} module file(s) of this project hold code not approved on this PC "
                         f"({', '.join(os.path.relpath(p, modules_dir) for p in modules_waiting)}). Open the project "
                         f"again and approve them before saving it as an example.")
    target = os.path.join(folder or examples_dir(), name)
    # built whole in a folder of its own, then put in place of the old example: nothing of the old one stays, and
    # files the workspace takes from the old example (an example opened and saved again) are copied first
    stage = target + ".saving"
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(stage)
    try:
        info = _write_example(ws, name, stage, modules_dir)
        _replace_folder(target, stage)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return dict(info, path=os.path.join(target, name + WS_EXT))


def _next_to_recordings(template: str) -> str:
    """An author's absolute Save template moved next to each recording ({folder}, the dialog's option), keeping its
    placeholder folders: …\\out\\{name}\\result.npz -> {folder}\\{name}\\result.npz. (A frame without files keeps
    its template: it has no recording to save next to.)"""
    parts = os.path.normpath(template).split(os.sep)
    first = next(i for i, part in enumerate(parts) if "{" in part)
    return os.path.join("{folder}", *parts[first:])


def _write_example(ws: Workspace, name: str, stage: str, modules_dir: str | None) -> dict:
    cp = _Copier(stage)
    graph = ws.graph.to_dict()            # absolute paths

    def walk(g, frame_mode=None):
        for n in g.get("nodes", []):
            if n.get("type") == "data" and n.get("path"):
                n["path"] = cp.copy(n["path"])
            elif n.get("type") == "sink" and n.get("path"):
                if "{" in n["path"]:   # a Save template in a For each frame
                    if os.path.isabs(n["path"]) and frame_mode != "none":
                        n["path"] = _next_to_recordings(n["path"])
                else:
                    n["path"] = cp.copy(n["path"], RESULTS) if os.path.exists(n["path"]) else os.path.join(
                        stage, RESULTS, os.path.basename(n["path"]))
            elif n.get("type") == "foreach":
                sub = os.path.join(DATA, n.get("title") or "For each file")
                # an example lists its recordings (a folder pattern would have to be rewritten for every layout)
                if n.get("mode") == "files":
                    files = n.get("files") or []
                elif n.get("mode", "pattern") == "pattern" and n.get("pattern"):
                    files = expand_pattern(n["pattern"])
                else:
                    files = None
                if files is not None:
                    n["files"], n["mode"], n["pattern"] = [cp.copy(f, sub) for f in files], "files", ""
                if n.get("preview"):
                    n["preview"] = cp.mapping.get(os.path.normpath(n["preview"]), n["preview"])
            if isinstance(n.get("inner"), dict):
                walk(n["inner"], frame_mode if n.get("type") != "foreach" else (n.get("mode") or "pattern"))

    walk(graph)
    if modules_dir and os.path.isdir(modules_dir):
        copied = os.path.join(stage, MODULES)
        shutil.copytree(modules_dir, copied, dirs_exist_ok=True, ignore=_not_copied)
        from nims.framework.core import user_modules
        waiting = user_modules.unapproved_files(copied)
        if waiting:   # what the example will load (approved when opened) must be code approved here
            raise ValueError(f"{len(waiting)} module file(s) of this project hold code not approved on this PC "
                             f"({', '.join(os.path.relpath(p, copied) for p in waiting)}).")
    data = {"format": WS_FORMAT, "version": WS_VERSION, "locked": True,
            "graph": map_paths(graph, lambda p: relativize(p, stage))}
    with open(os.path.join(stage, name + WS_EXT), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return {"files": cp.files, "bytes": cp.bytes}


def _not_copied(folder: str, names: list[str]) -> list[str]:
    """Left out of an example's modules: caches, and links / junctions (the loader does not follow them either,
    and a copy would turn their targets into files of the example)."""
    def link(name):
        path = os.path.join(folder, name)
        return os.path.islink(path) or getattr(os.path, "isjunction", lambda p: False)(path)
    return [n for n in names if n == "__pycache__" or link(n)]


def _replace_folder(target: str, stage: str):
    """Put `stage` where `target` is (the old folder goes)."""
    from nims.framework.datatype.lazy import close_files
    old = target + ".old"
    shutil.rmtree(old, ignore_errors=True)
    if os.path.exists(target):
        try:
            os.replace(target, old)
        except PermissionError:   # Windows: a recording of the old example still open (read in parts)
            close_files()
            os.replace(target, old)
    os.replace(stage, target)
    shutil.rmtree(old, ignore_errors=True)


__all__ = ["ENV", "examples_dir", "example_path", "exists", "list_examples", "save_as_example"]
