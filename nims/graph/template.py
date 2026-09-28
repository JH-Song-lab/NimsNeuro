"""Pipeline templates (.nimspipe): a group's structure and parameters, without data.

Loading a template places a fresh GroupNode that reproduces the same processing.
"""
from __future__ import annotations

import json

from .model import Graph, GroupNode, new_id
from .serialize import map_paths

PIPE_FORMAT = "nims-pipeline"
PIPE_VERSION = 1
PIPE_EXT = ".nimspipe"


def _strip_state(g: dict) -> dict:
    for n in g.get("nodes", []):
        n.pop("summary", None)
        n.pop("saved", None)
        if n.get("type") == "group":
            _strip_state(n.get("inner", {}))
    return g


def template_dict(group: GroupNode) -> dict:
    inner = _strip_state(map_paths(group.inner.to_dict(), lambda p: p))
    return {"format": PIPE_FORMAT, "version": PIPE_VERSION, "title": group.title, "inner": inner}


def save_template(group: GroupNode, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(template_dict(group), f, indent=2, ensure_ascii=False)


def group_from_template(d: dict, pos=(0.0, 0.0)) -> GroupNode:
    if d.get("format") != PIPE_FORMAT:
        raise ValueError("Not a NIMS pipeline template.")
    g = GroupNode(inner=Graph.from_dict(d.get("inner", {})), title=d.get("title", "Group"), pos=pos)
    g.id = new_id()
    return g


def load_template(path: str, pos=(0.0, 0.0)) -> GroupNode:
    with open(path, encoding="utf-8") as f:
        return group_from_template(json.load(f), pos)
