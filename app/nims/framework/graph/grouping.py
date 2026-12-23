"""Group selected nodes into a subsystem (GroupNode) and back."""
from __future__ import annotations

from .model import Graph, GroupInputNode, GroupNode, GroupOutputNode, Link


def _move_link(src: Graph, dst: Graph, link: Link):
    src.links.pop(link.id, None)
    src.emit("link_removed", link=link)
    dst.links[link.id] = link
    dst.emit("link_added", link=link)


def _add_link(g: Graph, *args) -> Link:
    l = Link(*args)
    g.links[l.id] = l
    g.emit("link_added", link=l)
    return l


def group_nodes(graph: Graph, node_ids: set[str], title: str = "Group", note_ids=()) -> GroupNode:
    """Replace the given nodes by one GroupNode. Boundary links become group ports.

    Results already held by sinks are kept (grouping does not change what is computed).
    Notes listed in `note_ids` move into the group with the blocks.
    """
    sel = {i for i in node_ids if i in graph.nodes}
    if not sel:
        raise ValueError("Nothing to group.")
    nodes = [graph.nodes[i] for i in sel]
    xs = [n.pos[0] for n in nodes]
    ys = [n.pos[1] for n in nodes]
    group = GroupNode(title=title, pos=(sum(xs) / len(xs), sum(ys) / len(ys)))
    inner = group.inner

    internal = [l for l in graph.links.values() if l.src in sel and l.dst in sel]
    incoming = [l for l in graph.links.values() if l.src not in sel and l.dst in sel]
    outgoing = [l for l in graph.links.values() if l.src in sel and l.dst not in sel]

    for l in internal:
        _move_link(graph, inner, l)
    for l in incoming + outgoing:
        graph.links.pop(l.id, None)
        graph.emit("link_removed", link=l)
    for n in nodes:
        graph.nodes.pop(n.id)
        graph.emit("node_removed", node=n)
        n.graph = inner
        inner.nodes[n.id] = n

    for nid in note_ids:
        note = graph.notes.get(nid)
        if note is not None:
            graph.remove_note(note)
            inner.add_note(note)

    graph.add_node(group)

    # one group input per distinct outside source
    ins: dict[tuple, GroupInputNode] = {}
    for l in sorted(incoming, key=lambda l: inner.nodes[l.dst].pos[1]):
        key = (l.src, l.src_port)
        if key not in ins:
            gi = GroupInputNode(name=f"in{len(ins) + 1}", pos=(min(xs) - 200, inner.nodes[l.dst].pos[1]))
            inner.add_node(gi)
            ins[key] = gi
            _add_link(graph, l.src, l.src_port, group.id, gi.name)
        _add_link(inner, ins[key].id, "out", l.dst, l.dst_port)

    outs: dict[tuple, GroupOutputNode] = {}
    for l in sorted(outgoing, key=lambda l: inner.nodes[l.src].pos[1]):
        key = (l.src, l.src_port)
        if key not in outs:
            go = GroupOutputNode(name=f"out{len(outs) + 1}", pos=(max(xs) + 250, inner.nodes[l.src].pos[1]))
            inner.add_node(go)
            outs[key] = go
            _add_link(inner, l.src, l.src_port, go.id, "in")
        _add_link(graph, group.id, outs[key].name, l.dst, l.dst_port)

    # a group with no ports yet still gets one in/out so it can be wired later
    if not ins:
        inner.add_node(GroupInputNode(name="in1", pos=(min(xs) - 200, min(ys))))
    if not outs:
        inner.add_node(GroupOutputNode(name="out1", pos=(max(xs) + 250, min(ys))))
    return group


def ungroup(graph: Graph, group: GroupNode) -> list[str]:
    """Inline a group's nodes back into `graph`. Returns the ids of the restored nodes."""
    inner = group.inner
    gx, gy = group.pos
    real = [n for n in inner.nodes.values() if not isinstance(n, (GroupInputNode, GroupOutputNode))]
    cx = sum(n.pos[0] for n in real) / len(real) if real else 0
    cy = sum(n.pos[1] for n in real) / len(real) if real else 0
    by_name_in = {n.name: n for n in group.input_nodes()}
    by_name_out = {n.name: n for n in group.output_nodes()}

    outer_in = [l for l in graph.links.values() if l.dst == group.id]
    outer_out = [l for l in graph.links.values() if l.src == group.id]
    for l in outer_in + outer_out:
        graph.links.pop(l.id)
        graph.emit("link_removed", link=l)
    graph.nodes.pop(group.id)
    graph.emit("node_removed", node=group)

    for n in real:
        n.graph = graph
        n.pos = (n.pos[0] - cx + gx, n.pos[1] - cy + gy)
        graph.nodes[n.id] = n
        graph.emit("node_added", node=n)
    for note in list(inner.notes.values()):
        inner.remove_note(note)
        note.pos = (note.pos[0] - cx + gx, note.pos[1] - cy + gy)
        graph.add_note(note)

    port_ids = {n.id for n in inner.nodes.values() if isinstance(n, (GroupInputNode, GroupOutputNode))}
    for l in list(inner.links.values()):
        if l.src not in port_ids and l.dst not in port_ids:
            _add_link(graph, l.src, l.src_port, l.dst, l.dst_port)
    for ol in outer_in:
        gi = by_name_in.get(ol.dst_port)
        if gi:
            for il in inner.output_links(gi):
                if il.dst not in port_ids:
                    _add_link(graph, ol.src, ol.src_port, il.dst, il.dst_port)
    for ol in outer_out:
        go = by_name_out.get(ol.src_port)
        il = inner.input_link(go, "in") if go else None
        if il and il.src not in port_ids:
            _add_link(graph, il.src, il.src_port, ol.dst, ol.dst_port)
    return [n.id for n in real]
