"""Workspace file (.nimsws): the graph, parameters and file paths only - never data.

Paths are stored relative to the workspace file when possible, so a workspace
folder can be moved as a whole.
"""
from __future__ import annotations

import copy
import json
import os

from .model import Graph

WS_FORMAT = "nims-workspace"
WS_VERSION = 1
WS_EXT = ".nimsws"


def _is_template(path: str) -> bool:
    """A Save path inside a For-each frame with {name}-style placeholders (kept as typed)."""
    return "{" in path and "}" in path


def map_paths(graph_dict: dict, fn) -> dict:
    """Return a copy of a graph dict with fn(path) applied to every data/sink path (recursive).

    For-each frames: their file pattern / file list is mapped too; Save path templates such as
    "{folder}/{name}_filt.nwb" are left as they are.
    """
    d = copy.deepcopy(graph_dict)

    def walk(g):
        for n in g.get("nodes", []):
            if n.get("type") in ("data", "sink") and n.get("path") and not _is_template(n["path"]):
                n["path"] = fn(n["path"])
            if n.get("type") == "foreach":
                if n.get("pattern"):
                    n["pattern"] = fn(n["pattern"])
                if n.get("files"):
                    n["files"] = [fn(f) for f in n["files"]]
                if n.get("preview"):
                    n["preview"] = fn(n["preview"])
            if isinstance(n.get("inner"), dict):
                walk(n["inner"])
    walk(d)
    return d


def iter_paths(graph_dict: dict):
    """Yield (node_dict) for every node carrying a path (recursive). The files of a For-each frame
    with an explicit file list are yielded as {"path": file} (a pattern is not expanded)."""
    for n in graph_dict.get("nodes", []):
        if n.get("type") in ("data", "sink") and n.get("path") and not _is_template(n["path"]):
            yield n
        if n.get("type") == "foreach" and n.get("mode") == "files":
            for f in n.get("files") or []:
                yield {"path": f}
        if isinstance(n.get("inner"), dict):
            yield from iter_paths(n["inner"])


def relativize(path: str, base_dir: str) -> str:
    try:
        rel = os.path.relpath(path, base_dir)
    except ValueError:  # different drive on Windows
        return path
    return rel.replace("\\", "/")


def absolutize(path: str, base_dir: str) -> str:
    if os.path.isabs(path):
        return os.path.normpath(path)
    return os.path.normpath(os.path.join(base_dir, path))


class Workspace:
    def __init__(self, graph: Graph | None = None, path: str | None = None, locked: bool = False):
        self.graph = graph or Graph()
        self.path = path
        self.locked = locked   # an example (graph/examples.py): opened as an untitled copy, never saved over

    @property
    def base_dir(self) -> str:
        return os.path.dirname(os.path.abspath(self.path)) if self.path else os.getcwd()

    def to_dict(self, base_dir: str | None = None) -> dict:
        base = base_dir or self.base_dir
        return {"format": WS_FORMAT, "version": WS_VERSION,
                "graph": map_paths(self.graph.to_dict(), lambda p: relativize(p, base))}

    def save(self, path: str | None = None):
        if path:
            self.path = path
        if not self.path:
            raise ValueError("No workspace path.")
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "Workspace":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        if d.get("format") != WS_FORMAT:
            raise ValueError("Not a NIMS workspace file.")
        base = os.path.dirname(os.path.abspath(path))
        g = Graph.from_dict(map_paths(d.get("graph", {}), lambda p: absolutize(p, base)))
        return cls(g, path, locked=bool(d.get("locked")))
