"""Graph of blocks and links (Qt-free), with change events and invalidation."""
from __future__ import annotations

from dataclasses import dataclass, field

from nims.framework.core.registry import types_compatible

from .nodes import ForEachNode, GroupNode, GroupOutputNode, Node, ProcessorNode, SinkNode, new_id, node_from_dict
from .note import Note


@dataclass
class Link:
    src: str
    src_port: str
    dst: str
    dst_port: str
    id: str = field(default_factory=new_id)

    def to_dict(self):
        return {"id": self.id, "src": self.src, "src_port": self.src_port,
                "dst": self.dst, "dst_port": self.dst_port}


class GraphError(Exception):
    pass


class Graph:
    def __init__(self):
        self.nodes: dict[str, Node] = {}
        self.links: dict[str, Link] = {}
        self.notes: dict[str, Note] = {}  # sticky notes (not part of the pipeline)
        self.parent: GroupNode | None = None
        self.listeners: list = []
        self.dropped_links: list[str] = []   # links of a loaded workspace left out: "a.out → b.in (why)"

    # events ---------------------------------------------------------------
    def emit(self, event: str, **kw):
        """Notify listeners. Events bubble up to enclosing graphs; `graph` is where it happened."""
        kw.setdefault("graph", self)
        for cb in list(self.listeners):
            cb(event, **kw)
        if self.parent is not None and self.parent.graph is not None:
            self.parent.graph.emit(event, **kw)

    def root(self) -> "Graph":
        g = self
        while g.parent is not None and g.parent.graph is not None:
            g = g.parent.graph
        return g

    # structure ------------------------------------------------------------
    def add_node(self, node: Node) -> Node:
        if node.id in self.nodes:
            node.id = new_id()
        node.graph = self
        self.nodes[node.id] = node
        self.emit("node_added", node=node)
        return node

    def remove_node(self, node: Node):
        for l in [l for l in self.links.values() if node.id in (l.src, l.dst)]:
            self.disconnect(l)
        self.nodes.pop(node.id, None)
        node.graph = None
        self.emit("node_removed", node=node)

    # notes ------------------------------------------------------------------
    def add_note(self, note: Note) -> Note:
        if note.id in self.notes:
            note.id = new_id()
        self.notes[note.id] = note
        self.emit("note_added", note=note)
        return note

    def remove_note(self, note: Note):
        if self.notes.pop(note.id, None) is not None:
            self.emit("note_removed", note=note)

    def update_note(self, note: Note, **changes):
        """Change text / pos / size / color of a note (emits note_changed if anything differs)."""
        changes = {k: (tuple(v) if k in ("pos", "size") else v) for k, v in changes.items()}
        if any(getattr(note, k) != v for k, v in changes.items()):
            for k, v in changes.items():
                setattr(note, k, v)
            self.emit("note_changed", note=note)

    def can_connect(self, src: Node, src_port: str, dst: Node, dst_port: str) -> str | None:
        """None if the link is valid, otherwise a reason."""
        if src is dst:
            return "Cannot connect a block to itself."
        if src_port not in src.outputs():
            return f"'{src.title}' has no output '{src_port}'."
        if dst_port not in dst.inputs():
            return f"'{dst.title}' has no input '{dst_port}'."
        st, dt = src.outputs()[src_port], dst.inputs()[dst_port]
        if not types_compatible(st, dt):
            hint = getattr(dst, "type_hint", "")
            return f"Type mismatch: {st.__name__} → {dt.__name__}." + (f" {hint}" if hint else "")
        if src.id in self.downstream(dst) or src.id == dst.id:
            return "This link would create a cycle."
        return None

    def connect(self, src: Node, src_port: str, dst: Node, dst_port: str) -> Link:
        reason = self.can_connect(src, src_port, dst, dst_port)
        if reason:
            raise GraphError(reason)
        old = self.input_link(dst, dst_port)
        if old:
            self.disconnect(old)
        link = Link(src.id, src_port, dst.id, dst_port)
        self.links[link.id] = link
        self.emit("link_added", link=link)
        self.invalidate_from(dst)
        return link

    def disconnect(self, link: Link):
        if self.links.pop(link.id, None) is None:
            return
        self.emit("link_removed", link=link)
        dst = self.nodes.get(link.dst)
        if dst:
            self.invalidate_from(dst)

    # queries --------------------------------------------------------------
    def input_link(self, node: Node, port: str) -> Link | None:
        return next((l for l in self.links.values() if l.dst == node.id and l.dst_port == port), None)

    def output_links(self, node: Node, port: str | None = None) -> list[Link]:
        return [l for l in self.links.values() if l.src == node.id and (port is None or l.src_port == port)]

    def upstream_type(self, node: Node, port: str) -> type | None:
        l = self.input_link(node, port)
        if l is None or l.src not in self.nodes:
            return None
        return self.nodes[l.src].outputs().get(l.src_port)

    def downstream(self, node: Node) -> set[str]:
        seen, stack = set(), [node.id]
        while stack:
            nid = stack.pop()
            for l in self.links.values():
                if l.src == nid and l.dst not in seen:
                    seen.add(l.dst)
                    stack.append(l.dst)
        return seen

    def upstream(self, node: Node) -> set[str]:
        seen, stack = set(), [node.id]
        while stack:
            nid = stack.pop()
            for l in self.links.values():
                if l.dst == nid and l.src not in seen:
                    seen.add(l.src)
                    stack.append(l.src)
        return seen

    def topo_order(self, subset: set[str] | None = None) -> list[Node]:
        ids = set(self.nodes) if subset is None else set(subset)
        indeg = {i: 0 for i in ids}
        for l in self.links.values():
            if l.src in ids and l.dst in ids:
                indeg[l.dst] += 1
        ready = sorted((i for i, d in indeg.items() if d == 0), key=lambda i: self.nodes[i].pos[0])
        out = []
        while ready:
            i = ready.pop(0)
            out.append(self.nodes[i])
            for l in self.links.values():
                if l.src == i and l.dst in ids:
                    indeg[l.dst] -= 1
                    if indeg[l.dst] == 0:
                        ready.append(l.dst)
        return out

    def sinks(self) -> list[SinkNode]:
        return [n for n in self.nodes.values() if isinstance(n, SinkNode)]

    def output_blocks(self) -> list[Node]:
        """Every RAM/Save block (and For-each frame) in execution order, recursing into groups."""
        out = []
        for n in self.topo_order():
            if isinstance(n, (SinkNode, ForEachNode)):
                out.append(n)
            elif isinstance(n, GroupNode):
                out.extend(n.inner.output_blocks())
        return out

    def all_dropped_links(self) -> list[str]:
        """Links left out when this graph (and the groups / frames in it) was loaded."""
        out = list(self.dropped_links)
        for n in self.iter_all():
            if isinstance(n, (GroupNode, ForEachNode)):
                out += n.inner.dropped_links
        return out

    def iter_all(self):
        """All nodes, recursing into groups and For-each frames."""
        for n in self.nodes.values():
            yield n
            if isinstance(n, (GroupNode, ForEachNode)):
                yield from n.inner.iter_all()

    # invalidation -----------------------------------------------------------
    def invalidate_from(self, node: Node, propagate_up: bool = True, include_self: bool = True):
        """Mark `node` (unless include_self=False) and everything downstream as out of date."""
        affected = [node.id] * include_self + sorted(self.downstream(node))
        if not affected:
            return
        for nid in affected:
            n = self.nodes.get(nid)
            if n is not None:
                n.invalidate()
        if propagate_up and self.parent is not None and self.parent.graph is not None:
            # a group changes when a change reaches one of its outputs; a For-each frame on any change
            # inside it (its Save blocks write files even when no table leaves the loop)
            touches_output = (isinstance(self.parent, ForEachNode)
                              or any(isinstance(self.nodes.get(i), GroupOutputNode) for i in affected))
            if touches_output:
                self.parent.graph.invalidate_from(self.parent)
        self.emit("invalidated", nodes=affected)

    # serialization ----------------------------------------------------------
    def to_dict(self) -> dict:
        d = {"nodes": [n.to_dict() for n in self.nodes.values()],
             "links": [l.to_dict() for l in self.links.values()]}
        if self.notes:
            d["notes"] = [n.to_dict() for n in self.notes.values()]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Graph":
        g = cls()
        for nd in d.get("nodes", []):
            n = node_from_dict(nd)
            n.graph = g
            g.nodes[n.id] = n
        for ld in d.get("links", []):
            src, dst = g.nodes.get(ld["src"]), g.nodes.get(ld["dst"])
            if src is None or dst is None:
                continue
            # a block that no longer has this output (e.g. PSTH's old "psth"): the link would hide in the graph
            # and fail the block it feeds, so it is left out and reported (outputs only: inputs may be variadic)
            what = f'{src.title}.{ld["src_port"]} → {dst.title}.{ld["dst_port"]}'
            if isinstance(src, ProcessorNode) and src.spec is not None and ld["src_port"] not in src.outputs():
                g.dropped_links.append(f"{what} (the output no longer exists)")
                continue
            # a loop (only a hand-edited or damaged file has one: the canvas refuses it): a block would wait for
            # itself, and asking what flows through it would never end
            if ld["src"] == ld["dst"] or ld["src"] in g.downstream(dst):
                g.dropped_links.append(f"{what} (it would make a loop)")
                continue
            l = Link(ld["src"], ld["src_port"], ld["dst"], ld["dst_port"], id=ld.get("id") or new_id())
            g.links[l.id] = l
        for nd in d.get("notes", []):
            note = Note.from_dict(nd)
            g.notes[note.id] = note
        return g
