"""Group block (subsystem) and its In/Out port blocks."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..graph import Graph

from nims.framework.datatype import DataObject

from .base import Node
from .processor_node import ProcessorNode


class GroupInputNode(Node):
    type_name = "group_input"

    def __init__(self, name: str = "in", **kw):
        super().__init__(**kw)
        self.name = name
        self.title = self.title or name

    def outputs(self):
        return {"out": DataObject}

    def to_dict(self):
        return dict(super().to_dict(), name=self.name)

    @classmethod
    def from_dict(cls, d):
        n = cls(name=d.get("name", "in"))
        n._load_common(d)
        return n


class GroupOutputNode(Node):
    type_name = "group_output"

    def __init__(self, name: str = "out", **kw):
        super().__init__(**kw)
        self.name = name
        self.title = self.title or name

    def inputs(self):
        return {"in": DataObject}

    def to_dict(self):
        return dict(super().to_dict(), name=self.name)

    @classmethod
    def from_dict(cls, d):
        n = cls(name=d.get("name", "out"))
        n._load_common(d)
        return n


class GroupNode(Node):
    type_name = "group"

    def __init__(self, inner: "Graph | None" = None, **kw):
        super().__init__(**kw)
        self.title = self.title or "Group"
        if inner is None:
            from ..graph import Graph
            inner = Graph()
        self.inner = inner
        self.inner.parent = self

    def _ports(self, cls):
        return sorted((n for n in self.inner.nodes.values() if isinstance(n, cls)),
                      key=lambda n: (n.pos[1], n.pos[0]))

    def input_nodes(self):
        return self._ports(GroupInputNode)

    def output_nodes(self):
        return self._ports(GroupOutputNode)

    def inputs(self):
        return {n.name: DataObject for n in self.input_nodes()}

    def outputs(self):
        out = {}
        for n in self.output_nodes():
            out[n.name] = self.inner.upstream_type(n, "in") or DataObject
        return out

    def invalidate(self):
        super().invalidate()
        for n in self.input_nodes():
            self.inner.invalidate_from(n, propagate_up=False)

    def summary(self):
        procs = [n.title for n in self.inner.topo_order() if isinstance(n, ProcessorNode)]
        return {"steps": " → ".join(procs) if procs else "(empty)"}

    def to_dict(self):
        return dict(super().to_dict(), inner=self.inner.to_dict())

    @classmethod
    def from_dict(cls, d):
        from ..graph import Graph
        n = cls(inner=Graph.from_dict(d.get("inner", {})))
        n._load_common(d)
        return n
