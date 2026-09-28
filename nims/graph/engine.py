"""Pull-based pipeline execution.

Running a target (usually a sink) pulls values through its upstream chain.
Processor outputs live only for the duration of one run (in a memo); sinks hold
results between runs (RAM) and/or on disk (Save). A sink that is DONE is reused
as-is, so downstream pipelines don't recompute what a sink already holds.
"""
from __future__ import annotations

from .model import (DONE, ERROR, IDLE, RUNNING, DataNode, Graph, GroupInputNode,
                    GroupNode, GroupOutputNode, Node, ProcessorNode, SinkNode)


class EvalError(Exception):
    def __init__(self, node: Node, message: str):
        super().__init__(f"{node.title}: {message}")
        self.node = node


class Cancelled(Exception):
    pass


class _Ctx:
    def __init__(self, engine: "Engine", graph: Graph, group_inputs: dict | None = None):
        self.engine = engine
        self.graph = graph
        self.group_inputs = group_inputs or {}  # port name -> zero-arg callable
        self.memo: dict[str, dict] = {}
        self.sub: dict[str, _Ctx] = {}

    def output(self, node: Node, port: str):
        if node.id not in self.memo:
            self.memo[node.id] = self.engine._compute(self, node)
        return self.memo[node.id][port]

    def input(self, node: Node, port: str):
        link = self.graph.input_link(node, port)
        if link is None:
            raise EvalError(node, f"input '{port}' is not connected")
        return self.output(self.graph.nodes[link.src], link.src_port)

    def group_ctx(self, group: GroupNode) -> "_Ctx":
        if group.id not in self.sub:
            providers = {n.name: (lambda port=n.name: self.input(group, port)) for n in group.input_nodes()}
            self.sub[group.id] = _Ctx(self.engine, group.inner, providers)
        return self.sub[group.id]


class Engine:
    def __init__(self, log=print):
        self.log = log
        self._cancel = False

    def cancel(self):
        self._cancel = True

    # public ---------------------------------------------------------------
    def run(self, graph: Graph, targets: list[Node] | None = None) -> list[EvalError]:
        """Evaluate targets (default: every sink, including sinks inside groups).

        Returns the list of errors; one failing branch does not stop the others.
        """
        self._cancel = False
        ctx = _Ctx(self, graph)
        errors: list[EvalError] = []
        for ctx_, node in self._targets(ctx, targets):
            try:
                if node.id not in ctx_.memo:
                    ctx_.memo[node.id] = self._compute(ctx_, node)
            except EvalError as e:
                errors.append(e)
                self.log(f"[error] {e}")
            except Cancelled:
                self.log("[cancelled]")
                break
        return errors

    def _targets(self, ctx: _Ctx, targets):
        if targets is not None:
            for t in targets:
                yield self._ctx_for(ctx, t), t
            return
        for n in ctx.graph.topo_order():
            if isinstance(n, SinkNode):
                yield ctx, n
            elif isinstance(n, GroupNode):
                yield from self._targets(ctx.group_ctx(n), None)

    @staticmethod
    def _ctx_for(root: _Ctx, node: Node) -> _Ctx:
        """Context of a node that may sit inside (nested) groups of the root graph."""
        chain = []
        g = node.graph
        while g is not None and g is not root.graph:
            if g.parent is None:
                raise ValueError(f"{node.title} is not part of the graph being run")
            chain.append(g.parent)
            g = g.parent.graph
        ctx = root
        for grp in reversed(chain):
            ctx = ctx.group_ctx(grp)
        return ctx

    # compute --------------------------------------------------------------
    def _compute(self, ctx: _Ctx, node: Node) -> dict:
        if self._cancel:
            raise Cancelled()
        try:
            if isinstance(node, DataNode):
                return {"out": self._data(node)}
            if isinstance(node, SinkNode):
                return {"out": self._sink(ctx, node)}
            if isinstance(node, ProcessorNode):
                return self._processor(ctx, node)
            if isinstance(node, GroupInputNode):
                provider = ctx.group_inputs.get(node.name)
                if provider is None:
                    raise EvalError(node, "group input is not connected outside the group")
                return {"out": provider()}
            if isinstance(node, GroupOutputNode):
                return {"out": ctx.input(node, "in")}
            if isinstance(node, GroupNode):
                return self._group(ctx, node)
            raise EvalError(node, f"cannot evaluate node type {node.type_name}")
        except (EvalError, Cancelled):
            if node.state == RUNNING:
                node.set_state(IDLE)
            raise
        except Exception as e:  # error raised by this node itself
            node.set_state(ERROR, f"{type(e).__name__}: {e}")
            raise EvalError(node, f"{type(e).__name__}: {e}") from e

    def _data(self, node: DataNode):
        if node.data is None:
            node.set_state(RUNNING)
            self.log(f"loading {node.path}")
            node.load()
        return node.data

    def _sink(self, ctx: _Ctx, node: SinkNode):
        if node.state == DONE:
            if node.result is not None:
                return node.result
            if node.has_file:
                return node.load_saved()
        value = ctx.input(node, "in")
        node.set_state(RUNNING)
        node.store(value)
        if node.mode == SinkNode.SAVE:
            self.log(f"saved {node.path}")
        return value

    def _processor(self, ctx: _Ctx, node: ProcessorNode):
        spec = node.spec
        if spec is None:
            raise EvalError(node, node.error or "unknown processor")
        inputs = {port: ctx.input(node, port) for port in spec.inputs}
        node.set_state(RUNNING)
        self.log(f"running {node.title}")
        out = spec.run(node.params, inputs)
        missing = set(spec.outputs) - set(out)
        if missing:
            raise ValueError(f"processor did not return outputs {sorted(missing)}")
        node.set_state(DONE)
        return out

    def _group(self, ctx: _Ctx, node: GroupNode):
        sub = ctx.group_ctx(node)
        out = {o.name: sub.output(o, "out") for o in node.output_nodes()}
        node.set_state(DONE)
        return out
