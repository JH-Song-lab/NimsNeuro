"""Pipeline templates (.nimspipe): a group's (or a For-each frame's) structure and parameters, without data.

Loading a template places a fresh GroupNode that reproduces the same processing. A template saved
from a For-each frame ("kind": "foreach") places a frame again, with its file pattern / file list,
core count and size; its blocks get fresh ids.
"""
from __future__ import annotations

import json

from .model import ForEachNode, Graph, GroupNode, new_id
from .serialize import map_paths

PIPE_FORMAT = "nims-pipeline"
PIPE_VERSION = 1
PIPE_EXT = ".nimspipe"
FRAME_KEYS = ("mode", "pattern", "files", "workers", "size", "pos", "view", "memo", "sweep")


def _strip_state(g: dict) -> dict:
    for n in g.get("nodes", []):
        n.pop("summary", None)
        n.pop("saved", None)
        if isinstance(n.get("inner"), dict):
            _strip_state(n["inner"])
    return g


def template_dict(group: GroupNode | ForEachNode) -> dict:
    inner = _strip_state(map_paths(group.inner.to_dict(), lambda p: p))
    d = {"format": PIPE_FORMAT, "version": PIPE_VERSION, "title": group.title, "inner": inner}
    if isinstance(group, ForEachNode):
        fd = group.to_dict()
        d["kind"] = "foreach"
        d["frame"] = {k: fd[k] for k in FRAME_KEYS if k in fd}
    return d


def save_template(group: GroupNode | ForEachNode, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(template_dict(group), f, indent=2, ensure_ascii=False)


def group_from_template(d: dict, pos=None) -> GroupNode | ForEachNode:
    """A GroupNode (or ForEachNode for a frame template) from a template dict, at `pos`."""
    if d.get("format") != PIPE_FORMAT:
        raise ValueError("Not a NIMS pipeline template.")
    if d.get("kind") == "foreach":
        from .foreach import reid_container
        fd = reid_container(dict(d.get("frame") or {}, type=ForEachNode.type_name, id=new_id(),
                                 title=d.get("title", "For each file"), inner=d.get("inner", {})))
        frame = ForEachNode.from_dict(fd)
        frame._fix_preview()
        if pos is not None:
            frame.move_to(pos)
        return frame
    g = GroupNode(inner=Graph.from_dict(d.get("inner", {})), title=d.get("title", "Group"),
                  pos=pos if pos is not None else (0.0, 0.0))
    g.id = new_id()
    return g


node_from_template = group_from_template


def load_template(path: str, pos=None) -> GroupNode | ForEachNode:
    with open(path, encoding="utf-8") as f:
        return group_from_template(json.load(f), pos)
