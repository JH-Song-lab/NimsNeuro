"""Undo / redo history of a workspace graph (Qt-free).

Design: snapshots, restored in place.
  * A step is a snapshot of the whole graph (`Graph.to_dict()`, recursive: groups, notes, and any
    container block whose dict has an "inner" graph). Run state (summaries, "saved", fingerprints)
    is ignored when comparing, so running a pipeline never creates a step.
  * Consecutive edits of the same block's parameters within COALESCE_S seconds merge into one step
    (typing in a field, dragging a threshold line).
  * Restoring does NOT rebuild the graph from the dict. It reconciles the live graph with the
    snapshot: blocks that still exist are updated in place, removed ones are detached, and blocks
    that come back reuse their old objects (kept in a graveyard while some step still mentions
    them). So a data block keeps its loaded samples, a RAM block keeps its result, and open viewer
    windows keep pointing at the same block objects. The usual graph events are emitted, so the
    canvas, live windows and invalidation follow automatically.

Block kinds that need more than the generic title / position / view / memo update register an
updater in UPDATERS (type_name -> fn(node, dict) -> bool "emitted node_changed itself"). Unknown
kinds whose saved dict differs are replaced by a fresh object built from the dict.
"""
from __future__ import annotations

import copy
import json
import os
import time
from dataclasses import dataclass, field
from typing import Callable

from nims.framework.core import params as P

from .model import (IDLE, MISSING, DataNode, Graph, GroupInputNode, GroupOutputNode, Link, Node, Note,
                    ProcessorNode, SinkNode, node_from_dict)

VOLATILE = ("summary", "saved", "result_fp", "kind")  # run state, not an edit
COALESCE_S = 1.5
DEFAULT_LIMIT = 100


# snapshots ------------------------------------------------------------------------------------
def strip_state(d: dict) -> dict:
    """Copy of a graph dict without run state (recursive)."""
    out = dict(d)
    nodes = []
    for nd in d.get("nodes", []):
        nd = {k: v for k, v in nd.items() if k not in VOLATILE}
        if isinstance(nd.get("inner"), dict):
            nd["inner"] = strip_state(nd["inner"])
        nodes.append(nd)
    out["nodes"] = nodes
    return out


def _canonical(d: dict) -> dict:
    """Blocks / links / notes sorted by id (recursive): restoring a step may re-add blocks in another
    order, which is not a change."""
    out = dict(d)
    nodes = []
    for nd in d.get("nodes", []):
        if isinstance(nd.get("inner"), dict):
            nd = dict(nd, inner=_canonical(nd["inner"]))
        nodes.append(nd)
    out["nodes"] = sorted(nodes, key=lambda n: str(n.get("id")))
    for k in ("links", "notes"):
        if k in d:
            out[k] = sorted(d[k], key=lambda x: str(x.get("id")))
    return out


def state_key(d: dict) -> str:
    return json.dumps(_canonical(strip_state(d)), sort_keys=True, default=str)


def _flatten(d: dict, path=(), out=None):
    """{"nodes": {(path, id): dict-without-inner}, "notes": {...}, "links": set}."""
    out = out if out is not None else {"nodes": {}, "notes": {}, "links": set()}
    for nd in d.get("nodes", []):
        k = path + (nd.get("id"),)
        out["nodes"][k] = {kk: v for kk, v in nd.items() if kk != "inner" and kk not in VOLATILE}
        if isinstance(nd.get("inner"), dict):
            _flatten(nd["inner"], k, out)
    for ld in d.get("links", []):
        out["links"].add((path, ld.get("id"), ld.get("src"), ld.get("src_port"), ld.get("dst"), ld.get("dst_port")))
    for nt in d.get("notes", []):
        out["notes"][path + (nt.get("id"),)] = nt
    return out


def change_key(old: dict, new: dict):
    """Key of a change that may merge with the next one (same block, parameters only), else None."""
    a, b = _flatten(old), _flatten(new)
    if a["links"] != b["links"] or a["nodes"].keys() != b["nodes"].keys() or a["notes"] != b["notes"]:
        return None
    diff = [k for k in a["nodes"] if json.dumps(a["nodes"][k], sort_keys=True, default=str)
            != json.dumps(b["nodes"][k], sort_keys=True, default=str)]
    if len(diff) != 1:
        return None
    k = diff[0]
    fields = {f for f in set(a["nodes"][k]) | set(b["nodes"][k]) if a["nodes"][k].get(f) != b["nodes"][k].get(f)}
    return ("params", k) if fields == {"params"} else None


def node_keys(d: dict, out=None) -> set:
    """{(id, type)} of every block in a graph dict (recursive)."""
    out = out if out is not None else set()
    for nd in d.get("nodes", []):
        out.add((nd.get("id"), nd.get("type")))
        if isinstance(nd.get("inner"), dict):
            node_keys(nd["inner"], out)
    return out


def is_attached(node: Node, root: Graph) -> bool:
    """True if `node` is reachable from `root` (directly or inside groups)."""
    n = node
    for _ in range(64):
        g = n.graph
        if g is None or g.nodes.get(n.id) is not n:
            return False
        if g is root:
            return True
        if g.parent is None:
            return False
        n = g.parent
    return False


# in-place updates per block kind --------------------------------------------------------------
def _update_common(node: Node, d: dict) -> bool:
    """Title / view / memo (returns True if a visible attribute changed). Position is set silently."""
    node.pos = tuple(d.get("pos", node.pos))
    view = d.get("view", "normal") if d.get("view") in ("min", "normal", "max") else "normal"
    new = (d.get("title", node.title), view, str(d.get("memo", "") or ""))
    if new == (node.title, node.view_mode, node.memo):
        return False
    node.title, node.view_mode, node.memo = new
    return True


def _update_processor(node: ProcessorNode, d: dict) -> bool:
    if node.spec is None:
        node._raw_params = copy.deepcopy(d.get("params") or {})
        return False
    disk = set(d.get("disk_inputs") or [])
    disk_changed = disk != node.disk_inputs
    for port in (node.disk_inputs | disk) if disk_changed else ():   # |▶ disk input marks
        node.set_disk_input(port, port in disk)
    target = P.from_dict(node.spec.params_cls, copy.deepcopy(d.get("params") or {}))
    if P.to_dict(target) == P.to_dict(node.params):
        return disk_changed
    node.set_params(target)  # emits node_changed; invalidates downstream when results change
    return True


def _update_data(node: DataNode, d: dict) -> bool:
    path, reader = d.get("path", node.path), d.get("reader", node.reader)
    if (path, reader) == (node.path, node.reader):
        return False
    node.path, node.reader = path, reader
    node.data = None
    node.cached_summary = dict(d.get("summary") or {})
    node.kind = d.get("kind")
    node.port_data, node.port_kinds = {}, dict(d.get("ports") or {})
    exists = os.path.exists(path)
    node.state, node.error = (IDLE, "") if exists else (MISSING, f"File not found: {path}")
    node.changed()
    return True


def _update_sink(node: SinkNode, d: dict) -> bool:
    target = (d.get("mode", node.mode), d.get("path", node.path), d.get("format", node.format))
    if target == (node.mode, node.path, node.format):
        return False
    node.mode, node.path, node.format = target
    if node.graph is not None:
        node.graph.emit("node_changed", node=node)
    return True


def _update_foreach(node, d: dict) -> bool:
    """For-each frame: file list / preview / sweep / cores / size (the inner graph is reconciled recursively)."""
    sweep = d.get("sweep")
    swept = sweep != node.sweep
    if swept:
        from .nodes.foreach_node import _clean_sweep
        node.sweep = _clean_sweep(sweep)
    target = (d.get("mode", node.mode), d.get("pattern", node.pattern), list(d.get("files") or []),
              d.get("preview", node.preview))
    size = tuple(d.get("size") or node.size)
    workers = int(d.get("workers", node.workers) or 0)
    looks = size != tuple(node.size) or workers != node.workers
    node.size, node.workers = size, workers
    if target != (node.mode, node.pattern, list(node.files), node.preview):
        preview_changed = target[3] != node.preview
        node.mode, node.pattern, node.files, node.preview = target[0], target[1], target[2], target[3]
        if preview_changed:
            node._preview_changed()
        node.changed()  # emits node_changed; blocks inside see the (new) current file
        return True
    if swept:
        node.changed()
        return True
    if looks and node.graph is not None:
        node.graph.emit("node_changed", node=node)
    return looks


def _update_group_port(node, d: dict) -> bool:
    name = d.get("name", node.name)
    if name == node.name:
        return False
    node.name = name
    if node.graph is not None:
        node.graph.emit("node_changed", node=node)
        group = node.graph.parent
        if group is not None and group.graph is not None:
            group.graph.emit("node_changed", node=group)
    return True


UPDATERS: dict[str, Callable[[Node, dict], bool]] = {
    "processor": _update_processor, "data": _update_data, "sink": _update_sink,
    "group_input": _update_group_port, "group_output": _update_group_port,
    "group": lambda node, d: False,  # the inner graph is reconciled recursively
    "foreach": _update_foreach,
    "foreach_file": lambda node, d: False,  # its path follows the frame's preview file
    "foreach_output": _update_group_port,
}


# history ----------------------------------------------------------------------------------------
@dataclass
class State:
    graph: dict
    key: str
    time: float = field(default_factory=time.monotonic)
    merge: tuple | None = None  # change_key of the edit that produced this state


class History:
    """Linear undo / redo over snapshots of `root` (see the module docstring)."""

    def __init__(self, root: Graph, limit: int = DEFAULT_LIMIT, coalesce_s: float = COALESCE_S):
        self.root = root
        self.limit = limit
        self.coalesce_s = coalesce_s
        self.restoring = False
        self.graveyard: dict[tuple, list[Node]] = {}
        self.states: list[State] = []
        self.index = -1
        self.reset()

    # recording ------------------------------------------------------------------------
    def snapshot(self) -> dict:
        return copy.deepcopy(self.root.to_dict())

    def reset(self):
        snap = self.snapshot()
        self.states = [State(snap, state_key(snap))]
        self.index = 0
        self.graveyard.clear()

    @property
    def can_undo(self) -> bool:
        return self.index > 0

    @property
    def can_redo(self) -> bool:
        return self.index < len(self.states) - 1

    def __call__(self, event: str, **kw):
        """Graph listener: remember removed blocks so undo can bring back the same objects."""
        if event == "node_removed":
            self._bury(kw["node"])

    def on_event(self, event: str, kw: dict):
        self(event, **kw)

    def _bury(self, node: Node):
        lst = self.graveyard.setdefault((node.id, node.type_name), [])
        if not any(n is node for n in lst):
            lst.append(node)

    def record(self, now: float | None = None) -> bool:
        """Add a step if the graph differs from the current state. Returns True if something changed."""
        if self.restoring:
            return False
        snap = self.snapshot()
        key = state_key(snap)
        top = self.states[self.index]
        if key == top.key:
            return False
        now = time.monotonic() if now is None else now
        merge = change_key(top.graph, snap)
        at_end = self.index == len(self.states) - 1
        if (merge is not None and at_end and self.index > 0 and top.merge == merge
                and now - top.time < self.coalesce_s):
            prev = self.states[self.index - 1]
            if key == prev.key:  # typed back to the value before: the step disappears
                self.states.pop()
                self.index -= 1
            else:
                self.states[self.index] = State(snap, key, now, merge)
            return True
        del self.states[self.index + 1:]
        self.states.append(State(snap, key, now, merge))
        self.index += 1
        if len(self.states) > self.limit:
            drop = len(self.states) - self.limit
            del self.states[:drop]
            self.index -= drop
        self._prune_graveyard()
        return True

    def _prune_graveyard(self):
        keep = set()
        for s in self.states:
            node_keys(s.graph, keep)
        for k in [k for k in self.graveyard if k not in keep]:
            del self.graveyard[k]

    # undo / redo ------------------------------------------------------------------------
    def undo(self) -> bool:
        if not self.can_undo:
            return False
        self.index -= 1
        self.apply(self.states[self.index].graph)
        return True

    def redo(self) -> bool:
        if not self.can_redo:
            return False
        self.index += 1
        self.apply(self.states[self.index].graph)
        return True

    def apply(self, d: dict):
        """Make the live graph equal to the snapshot `d`, reusing block objects wherever possible."""
        self.restoring = True
        try:
            self._prune(self.root, d)
            self._build(self.root, d)
        finally:
            self.restoring = False

    # reconcile ------------------------------------------------------------------------
    @staticmethod
    def _link_tuple(ld) -> tuple:
        if isinstance(ld, Link):
            return ld.src, ld.src_port, ld.dst, ld.dst_port
        return ld["src"], ld["src_port"], ld["dst"], ld["dst_port"]

    def _drop_stale(self, g: Graph, nid: str):
        """Remove an entry that points at a block living elsewhere (no events: it is not shown here)."""
        g.nodes.pop(nid, None)
        for l in [l for l in g.links.values() if nid in (l.src, l.dst)]:
            g.links.pop(l.id, None)

    def _prune(self, g: Graph, d: dict):
        """Top-down: remove links and blocks that the target does not have (blocks go to the graveyard)."""
        target_links = {ld["id"]: ld for ld in d.get("links", [])}
        for l in list(g.links.values()):
            ld = target_links.get(l.id)
            if ld is None or self._link_tuple(l) != self._link_tuple(ld):
                g.disconnect(l)
        target = {nd["id"]: nd for nd in d.get("nodes", [])}
        for n in list(g.nodes.values()):
            nd = target.get(n.id)
            if n.graph is not g:
                if nd is None or is_attached(n, self.root):
                    self._drop_stale(g, n.id)
                continue
            if nd is None or nd.get("type") != n.type_name:
                g.remove_node(n)
                self._bury(n)
            elif getattr(n, "inner", None) is not None and isinstance(nd.get("inner"), dict):
                self._prune(n.inner, nd["inner"])

    def _candidates(self, key: tuple):
        seen = set()

        def walk(graph):
            for n in list(graph.nodes.values()):
                yield n
                if getattr(n, "inner", None) is not None:
                    yield from walk(n.inner)

        for lst in list(self.graveyard.values()):
            for n in list(lst):
                for c in [n] + (list(walk(n.inner)) if getattr(n, "inner", None) is not None else []):
                    if id(c) not in seen and (c.id, c.type_name) == key:
                        seen.add(id(c))
                        yield c

    def _take(self, key: tuple) -> Node | None:
        """A detached block object for (id, type) (from the graveyard or inside a removed group)."""
        for n in self._candidates(key):
            if is_attached(n, self.root):
                continue
            old = n.graph
            if old is not None and old.nodes.get(n.id) is n:
                self._drop_stale(old, n.id)
            n.graph = None
            self._unbury(n)
            return n
        return None

    def _unbury(self, n: Node):
        lst = self.graveyard.get((n.id, n.type_name), [])
        for i, c in enumerate(lst):
            if c is n:
                del lst[i]
                break

    def _build(self, g: Graph, d: dict):
        """Top-down: update / add blocks, recurse into groups, then add links and sync notes."""
        self._prune(g, d)
        for nd in d.get("nodes", []):
            key = (nd["id"], nd["type"])
            n = g.nodes.get(nd["id"])
            if n is not None and n.graph is not g:
                if n.type_name == nd["type"] and not is_attached(n, self.root):
                    n.graph = g  # left behind here (e.g. by ungroup) and wanted back
                    self._unbury(n)
                    g.emit("node_added", node=n)
                else:
                    self._drop_stale(g, n.id)
                    n = None
            if n is None:
                n = self._take(key)
                if n is None:
                    n = node_from_dict(copy.deepcopy(nd))
                g.add_node(n)
            n = self._update(n, nd)
            if getattr(n, "inner", None) is not None and isinstance(nd.get("inner"), dict):
                self._build(n.inner, nd["inner"])
        self._sync_links(g, d)
        self._sync_notes(g, d)

    def _update(self, n: Node, nd: dict) -> Node:
        """Bring one block in line with its saved dict; returns the block (a new one if replaced)."""
        visible = _update_common(n, nd)
        fn = UPDATERS.get(n.type_name)
        if fn is None:
            def plain(x):
                return {k: v for k, v in x.items() if k not in VOLATILE and k != "inner"}
            if plain(n.to_dict()) != plain(nd):
                return self._replace(n, nd)
            emitted = False
        else:
            emitted = fn(n, nd)
        if visible and not emitted and n.graph is not None:
            n.graph.emit("node_changed", node=n)
        return n

    def _replace(self, n: Node, nd: dict) -> Node:
        """Block kind without an updater that changed: swap in a fresh object built from the dict."""
        g = n.graph
        g.remove_node(n)
        self._bury(n)
        return g.add_node(node_from_dict(copy.deepcopy(nd)))

    def _sync_links(self, g: Graph, d: dict):
        for ld in d.get("links", []):
            if ld["id"] in g.links or ld["src"] not in g.nodes or ld["dst"] not in g.nodes:
                continue
            old = g.input_link(g.nodes[ld["dst"]], ld["dst_port"])
            if old is not None:
                g.disconnect(old)
            link = Link(ld["src"], ld["src_port"], ld["dst"], ld["dst_port"], id=ld["id"])
            g.links[link.id] = link
            g.emit("link_added", link=link)
            g.invalidate_from(g.nodes[link.dst])

    @staticmethod
    def _sync_notes(g: Graph, d: dict):
        target = {nd["id"]: nd for nd in d.get("notes", [])}
        for note in list(g.notes.values()):
            if note.id not in target:
                g.remove_note(note)
        for nid, nd in target.items():
            fresh = Note.from_dict(nd)
            note = g.notes.get(nid)
            if note is None:
                g.add_note(fresh)
            else:
                g.update_note(note, text=fresh.text, pos=fresh.pos, size=fresh.size, color=fresh.color)


__all__ = ["History", "State", "UPDATERS", "change_key", "is_attached", "state_key", "strip_state"]
