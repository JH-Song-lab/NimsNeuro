"""Pull-based pipeline execution with fingerprint caching.

Running a target (usually a RAM/Save block) pulls values through its upstream chain.

Reuse, from cheapest to most expensive:
  1. RAM/Save blocks that already hold the result for the current pipeline (checkpoints).
  2. The fingerprint cache (nims/graph/cache.py): any block whose parameters and upstream are
     unchanged returns its previous result instead of recomputing.
  3. Otherwise the block runs; raw data blocks load their file only at this point.

commit=False ("preview", used by live windows) computes values without writing into RAM/Save
blocks; a normal Run commits.
"""
from __future__ import annotations

import hashlib
import json

from nims.core import params as P
from nims.core.warnings import collect

from .cache import OutputCache
from .model import (DONE, ERROR, IDLE, RUNNING, DataNode, Graph, GroupInputNode, GroupNode, GroupOutputNode, Node,
                    ProcessorNode, SinkNode)


class EvalError(Exception):
    def __init__(self, node: Node, message: str):
        super().__init__(f"{node.title}: {message}")
        self.node = node


class Cancelled(Exception):
    pass


def _hash(*parts) -> str:
    return hashlib.sha1(repr(parts).encode()).hexdigest()[:20]


def params_key(params) -> str:
    if params is None:
        return ""
    # normalise through the schema so 3 and 3.0 (int vs float field) give the same key;
    # view-only parameters (display settings) are not part of the key
    norm = P.result_dict(P.from_dict(type(params), P.to_dict(params)))
    return json.dumps(norm, sort_keys=True, default=str)


class _Ctx:
    def __init__(self, engine: "Engine", graph: Graph, group_inputs: dict | None = None,
                 group_fps: dict | None = None):
        self.engine = engine
        self.graph = graph
        self.group_inputs = group_inputs or {}  # port name -> zero-arg callable (value)
        self.group_fps = group_fps or {}        # port name -> zero-arg callable (fingerprint)
        self.memo: dict[str, dict] = {}
        self.fps: dict[str, str] = {}
        self.sub: dict[str, _Ctx] = {}

    # values -----------------------------------------------------------------
    def output(self, node: Node, port: str):
        if node.id not in self.memo:
            self.memo[node.id] = self.engine._compute(self, node)
        out = self.memo[node.id]
        if port not in out:
            raise EvalError(node, f"output '{port}' was not produced")
        return out[port]

    def input(self, node: Node, port: str):
        link = self.graph.input_link(node, port)
        if link is None:
            raise EvalError(node, f"input '{port}' is not connected")
        return self.output(self.graph.nodes[link.src], link.src_port)

    def group_ctx(self, group: GroupNode) -> "_Ctx":
        if group.id not in self.sub:
            names = [n.name for n in group.input_nodes()]
            providers = {n: (lambda port=n: self.input(group, port)) for n in names}
            fps = {n: (lambda port=n: self.input_fp(group, port)) for n in names}
            self.sub[group.id] = _Ctx(self.engine, group.inner, providers, fps)
        return self.sub[group.id]

    # fingerprints ---------------------------------------------------------------
    def input_fp(self, node: Node, port: str) -> str:
        link = self.graph.input_link(node, port)
        if link is None:
            return "unconnected"
        src = self.graph.nodes[link.src]
        if isinstance(src, GroupNode):
            sub = self.group_ctx(src)
            out = next((o for o in src.output_nodes() if o.name == link.src_port), None)
            return sub.fp(out) if out is not None else "unconnected"
        return _hash(self.fp(src), link.src_port)

    def fp(self, node: Node) -> str:
        if node.id in self.fps:
            return self.fps[node.id]
        if isinstance(node, DataNode):
            f = _hash("data", node.fingerprint_source())
        elif isinstance(node, ProcessorNode):
            ports = sorted(p for p in node.inputs() if self.graph.input_link(node, p) is not None)
            f = _hash("proc", node.processor, params_key(node.params), [(p, self.input_fp(node, p)) for p in ports])
        elif isinstance(node, SinkNode):
            f = self.input_fp(node, "in") if self.graph.input_link(node, "in") else _hash("sink", node.id)
        elif isinstance(node, GroupInputNode):
            provider = self.group_fps.get(node.name)
            f = provider() if provider else _hash("unbound", node.id)
        elif isinstance(node, GroupOutputNode):
            f = self.input_fp(node, "in")
        elif isinstance(node, GroupNode):
            sub = self.group_ctx(node)
            f = _hash("group", [sub.fp(o) for o in node.output_nodes()])
        else:
            f = _hash("node", node.id)
        self.fps[node.id] = f
        return f


class Engine:
    def __init__(self, log=print, cache: OutputCache | None = None, commit: bool = True):
        self.log = log
        self.cache = cache
        self.commit = commit
        self._cancel = False

    def cancel(self):
        self._cancel = True

    # public ---------------------------------------------------------------
    def run(self, graph: Graph, targets: list[Node] | None = None, commit: bool | None = None) -> list[EvalError]:
        """Evaluate targets (default: every RAM/Save block, including inside groups).

        Returns the list of errors; one failing branch does not stop the others.
        """
        self._cancel = False
        if commit is not None:
            self.commit = commit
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

    def evaluate(self, graph: Graph, node: Node, inputs: bool = True, outputs: bool = True) -> dict:
        """Values around one block: {"inputs": {port: value}, "outputs": {port: value}}.

        Used by live windows. Raises EvalError if something upstream fails.
        """
        self._cancel = False
        ctx = self._ctx_for(_Ctx(self, graph), node)
        res = {"inputs": {}, "outputs": {}, "fingerprint": ctx.fp(node)}
        if inputs:
            for port in node.inputs():
                if ctx.graph.input_link(node, port) is not None:
                    res["inputs"][port] = ctx.input(node, port)
        if outputs and node.outputs():
            if node.id not in ctx.memo:
                ctx.memo[node.id] = self._compute(ctx, node)
            res["outputs"] = dict(ctx.memo[node.id])
        return res

    def fingerprint(self, graph: Graph, node: Node) -> str:
        return self._ctx_for(_Ctx(self, graph), node).fp(node)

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
        connected = ctx.graph.input_link(node, "in") is not None
        fp_in = ctx.input_fp(node, "in") if connected else None
        current = node.state == DONE or (fp_in is not None and node.result_fp == fp_in)
        if current and node.result is not None:
            if node.state != DONE:
                node.set_state(DONE)
            return node.result
        if current and node.has_file:
            if node.state != DONE:
                node.set_state(DONE)
            return node.load_saved()
        value = ctx.input(node, "in")
        if not self.commit:  # preview: pass the value through without storing/writing
            return value
        node.set_state(RUNNING)
        node.store(value, fp_in)
        if node.mode == SinkNode.SAVE:
            self.log(f"saved {node.path}")
        return value

    def _processor(self, ctx: _Ctx, node: ProcessorNode):
        spec = node.spec
        if spec is None:
            raise EvalError(node, node.error or "unknown processor")
        fp = ctx.fp(node) if self.cache is not None else None
        if fp is not None:
            hit = self.cache.get(fp)
            if hit is not None:
                out, warnings = hit
                node.warnings = list(warnings)
                if node.state != DONE:
                    node.set_state(DONE)
                return out
        optional = spec.optional_inputs()
        inputs = {port: (None if port in optional and ctx.graph.input_link(node, port) is None
                         else ctx.input(node, port))
                  for port in spec.fixed_inputs()}
        for base in spec.variadic():
            inputs[base] = [ctx.input(node, p) for p in node.variadic_ports(base)]
        node.set_state(RUNNING)
        self.log(f"running {node.title}")
        with collect() as w:
            out = spec.run(node.params, inputs)
        node.warnings = list(w.messages)
        for msg in w.messages:
            self.log(f"[warning] {node.title}: {msg}")
        missing = set(node.outputs()) - set(out)
        if missing:
            raise ValueError(f"processor did not return outputs {sorted(missing)}")
        if fp is not None:
            self.cache.put(fp, (out, list(node.warnings)))
        node.set_state(DONE)
        return out

    def _group(self, ctx: _Ctx, node: GroupNode):
        sub = ctx.group_ctx(node)
        out = {o.name: sub.output(o, "out") for o in node.output_nodes()}
        node.set_state(DONE)
        return out
