"""Editing For-each frames (Qt-free): create, wrap a selection, move blocks in / out, remove a frame.

Membership: a block belongs to a frame when it is in the frame's inner graph. On the canvas the
blocks inside a frame are ordinary blocks drawn over the frame; the canvas decides membership by
geometry (a block whose centre is dropped inside the frame's rectangle moves into it) and calls
`move_nodes` here. The frame's own blocks ("Current file", "Loop output") always stay inside.

Links never cross the frame border:
  * inside -> outside: converted into a Loop output (`connect_out`), only for tables;
  * outside -> inside: not possible (the blocks inside get their data from "Current file");
  * when blocks are moved in / out, links that would cross the border are removed (and reported).

Frames cannot be nested, and group In/Out port blocks cannot move into a frame.
"""
from __future__ import annotations

import os

from nims.framework.core.registry import READERS, types_compatible
from nims.framework.datatype import TableData

from .graph import Graph, GraphError, Link
from .model import (CurrentFileNode, DataNode, ForEachNode, GroupInputNode, GroupOutputNode, LoopOutputNode, Node,
                    new_id)

BLOCK_W, BLOCK_H = 200.0, 130.0   # rough block size (positions are top-left corners)
HEADER_H = 64.0                   # room for the frame header (title, files, cores, Run)
FOOTER_H = 40.0


def can_be_member(node: Node) -> bool:
    """May this block be placed inside a frame?"""
    return not isinstance(node, (ForEachNode, GroupInputNode, GroupOutputNode))


def is_fixed_member(node: Node) -> bool:
    """Blocks that belong to their frame whatever their position."""
    return isinstance(node, (CurrentFileNode, LoopOutputNode))


def link_text(g: Graph, l: Link) -> str:
    s, d = g.nodes.get(l.src), g.nodes.get(l.dst)
    return f"{s.title if s else l.src}.{l.src_port} → {d.title if d else l.dst}.{l.dst_port}"


def default_pattern(path: str, reader: str | None = None) -> str:
    """'D:/rec/a.rhs' -> 'D:/rec/*.rhs' (folder recordings: every sibling folder of the same kind)."""
    path = os.path.normpath(path)
    spec = READERS.get(reader or "")
    if spec is not None and spec.folder:
        ext = spec.extensions[0] if spec.extensions else "*"
        return os.path.join(os.path.dirname(path), "*", f"*.{ext}")
    ext = os.path.splitext(path)[1]
    return os.path.join(os.path.dirname(path), f"*{ext}" if ext else "*")


# moving blocks between graphs ------------------------------------------------------------------
def _in_loop(g: Graph | None) -> bool:
    for _ in range(64):
        if g is None or g.parent is None:
            return False
        if isinstance(g.parent, ForEachNode):
            return True
        g = g.parent.graph
    return False


def _save_blocks(nodes) -> list:
    from .model import GroupNode, SinkNode
    out = []
    for n in nodes:
        if isinstance(n, SinkNode) and n.mode == SinkNode.SAVE:
            out.append(n)
        elif isinstance(n, GroupNode):
            out += _save_blocks(n.inner.nodes.values())
    return out


def _fit_save_paths(nodes, into_loop: bool, notes: list | None):
    """Save blocks entering a frame write one file per recording (the recording's name in front of their file
    name); leaving a frame, they write one file again."""
    from .per_file_names import to_fixed, to_per_file
    for n in _save_blocks(nodes):
        new = to_per_file(n.path) if into_loop else to_fixed(n.path)
        if new != n.path:
            n.path = new
            if notes is not None:
                what = (f"'{n.title}' now saves one file per recording: {os.path.basename(new)}" if into_loop else
                        f"'{n.title}' now saves one file: {os.path.basename(new)}" if new else
                        f"'{n.title}' saved next to each recording — choose its file name again")
                notes.append(what)
            if n.graph is not None:
                n.graph.emit("node_changed", node=n)


def move_nodes(src: Graph, dst: Graph, node_ids, notes: list | None = None) -> list[Link]:
    """Move blocks from `src` to `dst` (e.g. into / out of a frame). Links between the moved blocks
    move with them; links that would cross between the graphs are removed and returned. Save blocks that
    cross a frame border get a per-recording file name (or one fixed name again); `notes` collects what
    changed."""
    ids = [i for i in node_ids if i in src.nodes]
    if not ids or src is dst:
        return []
    was_loop, is_loop = _in_loop(src), _in_loop(dst)
    sel = set(ids)
    internal = [l for l in src.links.values() if l.src in sel and l.dst in sel]
    crossing = [l for l in src.links.values() if (l.src in sel) != (l.dst in sel)]
    for l in crossing:
        src.disconnect(l)
    for l in internal:
        src.links.pop(l.id, None)
        src.emit("link_removed", link=l)
    moved = []
    for i in ids:
        n = src.nodes.pop(i)
        src.emit("node_removed", node=n)
        n.graph = None
        moved.append(dst.add_node(n))
    taken = set(dst.links)
    for l in internal:
        if l.id in taken:
            l.id = new_id()
        dst.links[l.id] = l
        dst.emit("link_added", link=l)
    if was_loop != is_loop:
        _fit_save_paths(moved, is_loop, notes)
    for n in moved:
        n.invalidate()
    for n in moved:
        dst.invalidate_from(n)
    return crossing


def move_into(frame: ForEachNode, node_ids, notes: list | None = None) -> list[Link]:
    """Move blocks of the frame's outer graph into the frame (see move_nodes)."""
    g = frame.graph
    ids = [i for i in node_ids if i in g.nodes and can_be_member(g.nodes[i])]
    return move_nodes(g, frame.inner, ids, notes)


def move_out(frame: ForEachNode, node_ids, notes: list | None = None) -> list[Link]:
    """Move blocks out of the frame into its outer graph (its own Current file / Loop outputs stay)."""
    ids = [i for i in node_ids if i in frame.inner.nodes and not is_fixed_member(frame.inner.nodes[i])]
    return move_nodes(frame.inner, frame.graph, ids, notes)


# links across the border ---------------------------------------------------------------------------
def connect_out(frame: ForEachNode, src: Node, src_port: str, dst: Node, dst_port: str) -> LoopOutputNode:
    """Link a block inside the frame to one outside it, through a Loop output (tables only)."""
    inner, outer = frame.inner, frame.graph
    if src.graph is not inner or dst.graph is not outer:
        raise GraphError("connect_out: the source must be inside the frame and the destination outside.")
    st = src.outputs().get(src_port)
    if st is None:
        raise GraphError(f"'{src.title}' has no output '{src_port}'.")
    if not types_compatible(st, TableData):
        raise GraphError(f"{getattr(st, 'label', st.__name__)} data cannot leave the frame. {LoopOutputNode.type_hint}")
    lo = next((o for o in frame.output_nodes()
               if (l := inner.input_link(o, "in")) is not None and l.src == src.id and l.src_port == src_port), None)
    if lo is None:
        lo = next((o for o in frame.output_nodes() if inner.input_link(o, "in") is None), None)
        if lo is None:
            lo = inner.add_node(LoopOutputNode(name=frame.free_output_name(),
                                               pos=(frame.pos[0] + frame.size[0] - 130, src.pos[1])))
        inner.connect(src, src_port, lo, "in")
    outer.connect(frame, lo.name, dst, dst_port)
    return lo


# creating / removing frames ----------------------------------------------------------------------
def new_frame(graph: Graph, pos=(0.0, 0.0), size=ForEachNode.DEFAULT_SIZE, title: str = "For each file",
              pattern: str = "", files: list | None = None) -> ForEachNode:
    """Add an empty frame (Current file + one Loop output) at `pos` (top-left corner)."""
    frame = ForEachNode.new(pos=pos, size=size, title=title)
    if files:
        frame.mode, frame.files = ForEachNode.FILES, [os.path.normpath(f) for f in files]
    elif pattern:
        frame.pattern = pattern
    frame._fix_preview()
    graph.add_node(frame)
    return frame


def wrap_in_foreach(graph: Graph, node_ids, title: str = "For each file") -> tuple[ForEachNode, list[str]]:
    """Put the given blocks inside a new For-each frame. Returns (frame, report lines).

    The recording feeding the selection (a selected data block with links, else the data block
    outside that feeds it) becomes the frame's "Current file"; the frame loops over the files next
    to it with the same extension (preview = that file). Table links leaving the selection become
    Loop outputs; other links crossing the border are removed and reported.
    """
    sel = [graph.nodes[i] for i in node_ids if i in graph.nodes and can_be_member(graph.nodes[i])]
    if not sel:
        raise ValueError("Select the blocks to put inside the For-each frame first.")
    ids = {n.id for n in sel}
    report: list[str] = []
    incoming = [l for l in graph.links.values() if l.dst in ids and l.src not in ids]
    outgoing = [l for l in graph.links.values() if l.src in ids and l.dst not in ids]
    by_y = lambda n: (n.pos[1], n.pos[0])  # noqa: E731
    data_sel = sorted((n for n in sel if isinstance(n, DataNode) and graph.output_links(n)), key=by_y)
    data_out = sorted({graph.nodes[l.src] for l in incoming if isinstance(graph.nodes.get(l.src), DataNode)},
                      key=by_y)
    source = data_sel[0] if data_sel else (data_out[0] if data_out else None)
    source_selected = source is not None and source.id in ids

    inside = [n for n in sel if n is not source]
    pts = [n.pos for n in sel]
    min_x, max_x = min(p[0] for p in pts), max(p[0] for p in pts)
    min_y, max_y = min(p[1] for p in pts), max(p[1] for p in pts)
    left = min_x - (60.0 if source_selected else 260.0)
    top = min_y - HEADER_H - 40.0
    right = max_x + BLOCK_W + 190.0
    bottom = max_y + BLOCK_H + FOOTER_H + 30.0
    frame = ForEachNode(title=title, pos=(left, top), size=(right - left, bottom - top))
    if source is not None:
        frame.pattern = default_pattern(source.path, source.reader)
        frame.preview = os.path.normpath(source.path)
        frame._fix_preview()
    graph.add_node(frame)
    cur_pos = source.pos if source_selected else (left + 40.0, (source.pos[1] if source is not None else min_y))
    if not source_selected:
        cur_pos = (left + 40.0, min(max(cur_pos[1], min_y), max_y))
    cur = frame.inner.add_node(CurrentFileNode(pos=cur_pos))

    from_source = [l for l in graph.links.values()
                   if source is not None and l.src == source.id and l.dst in ids]
    others_in = [l for l in incoming if source is None or l.src != source.id]
    for l in others_in:
        report.append(f"removed link {link_text(graph, l)} (links cannot enter a For-each frame)")
    if source_selected:
        for l in graph.output_links(source):
            if l.dst not in ids:
                report.append(f"removed link {link_text(graph, l)} (its data block became 'Current file')")
    targets = [(l.dst, l.dst_port) for l in from_source]
    out_specs = [(l.src, l.src_port, l.dst, l.dst_port, link_text(graph, l)) for l in outgoing
                 if not (source_selected and l.src == source.id)]

    move_nodes(graph, frame.inner, [n.id for n in inside], report)
    if source_selected:
        graph.remove_node(source)
    for dst_id, port in targets:
        dst = frame.inner.nodes.get(dst_id)
        if dst is not None and frame.inner.can_connect(cur, "out", dst, port) is None:
            frame.inner.connect(cur, "out", dst, port)
    for src_id, sp, dst_id, dp, text in out_specs:
        src, dst = frame.inner.nodes.get(src_id), graph.nodes.get(dst_id)
        if src is None or dst is None:
            continue
        try:
            connect_out(frame, src, sp, dst, dp)
        except GraphError as e:
            report.append(f"removed link {text} ({e})")
    if not frame.output_nodes():
        frame.inner.add_node(LoopOutputNode(name="table", pos=(right - 180.0, top + HEADER_H + 50.0)))
    return frame, report


def remove_frame(graph: Graph, frame: ForEachNode) -> list[str]:
    """Remove the frame but keep its blocks (the inverse of wrapping). "Current file" becomes a data
    block of the preview file; links leaving through Loop outputs are restored. Returns the ids of
    the blocks now in `graph`."""
    inner = frame.inner
    cur = frame.current_node()
    cur_targets = [(l.dst, l.dst_port) for l in inner.output_links(cur)] if cur is not None else []
    lo_src = {}
    for o in frame.output_nodes():
        l = inner.input_link(o, "in")
        if l is not None:
            lo_src[o.name] = (l.src, l.src_port)
    outer_links = [(l.src_port, l.dst, l.dst_port) for l in graph.links.values() if l.src == frame.id]
    movable = [n.id for n in inner.nodes.values() if not is_fixed_member(n)]
    move_nodes(inner, graph, movable)
    ids = list(movable)
    if cur is not None and frame.preview:
        data = graph.add_node(DataNode(path=frame.preview, pos=cur.pos))
        ids.append(data.id)
        for dst_id, port in cur_targets:
            dst = graph.nodes.get(dst_id)
            if dst is not None and graph.can_connect(data, "out", dst, port) is None:
                graph.connect(data, "out", dst, port)
    for port, dst_id, dst_port in outer_links:
        src = lo_src.get(port)
        if src is None or src[0] not in graph.nodes or dst_id not in graph.nodes:
            continue
        s, d = graph.nodes[src[0]], graph.nodes[dst_id]
        if graph.can_connect(s, src[1], d, dst_port) is None:
            graph.connect(s, src[1], d, dst_port)
    graph.remove_node(frame)
    return ids


# ids --------------------------------------------------------------------------------------------
def _reid(d: dict) -> tuple[dict, dict]:
    """(copy of a graph dict with fresh ids, {old block id: new id})."""
    mapping = {nd["id"]: new_id() for nd in d.get("nodes", []) if "id" in nd}
    own = dict(mapping)
    nodes = []
    for nd in d.get("nodes", []):
        nd = dict(nd, id=mapping.get(nd.get("id"), new_id()))
        if isinstance(nd.get("inner"), dict):
            nd, inner_map = _reid_container(nd)
            mapping.update(inner_map)   # blocks inside groups too: a frame's sweep may name one
        nodes.append(nd)
    links = [dict(ld, id=new_id(), src=own.get(ld["src"], ld["src"]), dst=own.get(ld["dst"], ld["dst"]))
             for ld in d.get("links", [])]
    out = dict(d, nodes=nodes, links=links)
    if d.get("notes"):
        out["notes"] = [dict(nt, id=new_id()) for nt in d["notes"]]
    return out, mapping


def reid_dict(d: dict) -> dict:
    """Copy of a graph dict with fresh ids for every block, link and note (recursive), so a pasted or
    re-loaded frame never shares block ids with another one on the same canvas."""
    return _reid(d)[0]


def reid_container(d: dict) -> dict:
    """Copy of a group / frame dict whose inner graph gets fresh ids; a frame's parameter sweep follows its
    blocks to their new ids (its own id is left as it is)."""
    return _reid_container(d)[0]


def _reid_container(d: dict) -> tuple[dict, dict]:
    inner, mapping = _reid(d.get("inner") or {})
    out = dict(d, inner=inner)
    sweep = d.get("sweep")
    if sweep:
        axes = [sweep] if isinstance(sweep, dict) else sweep
        out["sweep"] = [dict(a, node=mapping.get(a.get("node"), a.get("node"))) for a in axes]
    return out, mapping


def copy_frame(frame: ForEachNode, offset=(40.0, 40.0)) -> ForEachNode:
    """A duplicate of a frame (fresh ids, shifted by `offset`; no run results)."""
    d = frame.to_dict()
    d["id"] = new_id()
    d = reid_container(d)
    f = ForEachNode.from_dict(d)
    f.move_by(*offset)
    return f


__all__ = ["can_be_member", "connect_out", "copy_frame", "default_pattern", "is_fixed_member", "move_into",
           "move_nodes", "move_out", "new_frame", "reid_container", "reid_dict", "remove_frame", "wrap_in_foreach"]
