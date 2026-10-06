"""Pull-based pipeline execution with fingerprint caching.

Running a target (usually a RAM/Save block) pulls values through its upstream chain.

Reuse, from cheapest to most expensive:
  1. RAM/Save blocks that already hold the result for the current pipeline (checkpoints).
  2. The fingerprint cache (nims/graph/cache.py): any block whose parameters and upstream are
     unchanged returns its previous result instead of recomputing.
  3. Otherwise the block runs; raw data blocks load their file only at this point.

commit=False ("preview", used by live windows) computes values without writing into RAM/Save
blocks; a normal Run commits.

For-each frames (nims/graph/nodes/foreach_node.py): blocks inside a frame are evaluated on the
frame's preview file (the "Current file" block is a data block whose path is the preview file), and
Save blocks there fill their path template ({name}, {folder}, ...) from that file. Computing the
frame itself runs the loop over every file (nims/graph/foreach_run.py, worker processes) on a commit
run; in preview mode the frame outputs its last loop result if it is current, else the preview
file's tables only.
"""
from __future__ import annotations

import hashlib
import json
import os

from nims.core import params as P
from nims.core.warnings import collect

from .cache import OutputCache
from .model import (DONE, ERROR, IDLE, RUNNING, CurrentFileNode, DataNode, ForEachNode, Graph, GroupInputNode,
                    GroupNode, GroupOutputNode, LoopOutputNode, Node, ProcessorNode, SinkNode)
from .nodes.foreach_node import STATUS_PORT, display_names, loop_vars, resolve_template, stack_tables, status_table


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
                 group_fps: dict | None = None, loop_vars: dict | None = None, loop_fp: str | None = None):
        self.engine = engine
        self.graph = graph
        self.group_inputs = group_inputs or {}  # port name -> zero-arg callable (value)
        self.group_fps = group_fps or {}        # port name -> zero-arg callable (fingerprint)
        self.loop_vars = loop_vars              # placeholders of the current file inside a For-each frame
        self.loop_fp = loop_fp                  # fixed fingerprint of "the current file" (structure only)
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

    def group_ctx(self, group) -> "_Ctx":
        if isinstance(group, ForEachNode):
            return self.loop_ctx(group)
        if group.id not in self.sub:
            names = [n.name for n in group.input_nodes()]
            providers = {n: (lambda port=n: self.input(group, port)) for n in names}
            fps = {n: (lambda port=n: self.input_fp(group, port)) for n in names}
            self.sub[group.id] = _Ctx(self.engine, group.inner, providers, fps, self.loop_vars, self.loop_fp)
        return self.sub[group.id]

    def loop_ctx(self, frame: ForEachNode) -> "_Ctx":
        """Context of the blocks inside a frame, evaluated on its preview file."""
        if frame.id not in self.sub:
            pv = os.path.normpath(frame.preview) if frame.preview else ""
            vars_ = None
            if pv:
                keys = [os.path.normcase(f) for f in frame.resolved_files()]
                index = keys.index(os.path.normcase(pv)) + 1 if os.path.normcase(pv) in keys else 1
                vars_ = loop_vars(pv, index)
            self.sub[frame.id] = _Ctx(self.engine, frame.inner, loop_vars=vars_ if vars_ is not None else {})
        return self.sub[frame.id]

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
        if isinstance(node, CurrentFileNode) and self.loop_fp is not None:
            f = self.loop_fp
        elif isinstance(node, DataNode):
            f = _hash("data", node.fingerprint_source())
        elif isinstance(node, ProcessorNode):
            ports = sorted(p for p in node.inputs() if self.graph.input_link(node, p) is not None)
            f = _hash("proc", node.processor, params_key(node.params), [(p, self.input_fp(node, p)) for p in ports])
        elif isinstance(node, SinkNode):
            f = self.input_fp(node, "in") if self.graph.input_link(node, "in") else _hash("sink", node.id)
        elif isinstance(node, GroupInputNode):
            provider = self.group_fps.get(node.name)
            f = provider() if provider else _hash("unbound", node.id)
        elif isinstance(node, (GroupOutputNode, LoopOutputNode)):
            f = self.input_fp(node, "in")
        elif isinstance(node, ForEachNode):
            base = _hash("foreach", node.files_signature(), self.engine.loop_signature(node))
            if self.engine.commit or (node.result is not None and node.result_fp == base):
                f = base  # the stacked result of every file
            else:  # preview without a current loop result: the preview file's tables only
                cur = node.current_node()
                f = _hash(base, "preview", cur.fingerprint_source() if cur is not None else None)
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
            if isinstance(n, (SinkNode, ForEachNode)):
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
            if isinstance(node, (GroupOutputNode, LoopOutputNode)):
                return {"out": ctx.input(node, "in")}
            if isinstance(node, GroupNode):
                return self._group(ctx, node)
            if isinstance(node, ForEachNode):
                return self._foreach(ctx, node)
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
        if ctx.loop_vars is not None and node.mode == SinkNode.SAVE:  # inside a For-each frame
            if not ctx.loop_vars:
                raise ValueError("The For-each frame has no files yet: choose a folder or files in its header.")
            target = node.store(value, fp_in, path=resolve_template(node.path, ctx.loop_vars))
            self.log(f"saved {target}")
            return value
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

    # For-each frames -----------------------------------------------------------------
    def loop_signature(self, frame: ForEachNode) -> str:
        """Fingerprint of a frame's inner pipeline, independent of the file (outputs + Save blocks)."""
        sub = _Ctx(self, frame.inner, loop_fp="<current file>")
        outs = [(o.name, sub.fp(o)) for o in frame.output_nodes()]
        saves = []
        for n in frame.inner.iter_all():
            if isinstance(n, SinkNode) and n.mode == SinkNode.SAVE:
                saves.append((self._ctx_for(sub, n).fp(n), n.path, n.format))
        return _hash(outs, sorted(saves))

    def _foreach(self, ctx: _Ctx, node: ForEachNode) -> dict:
        fp = ctx.fp(node)
        if node.result is not None and node.result_fp == fp:
            if node.state != DONE:
                node.set_state(DONE)
            return node.result
        if not self.commit:
            return self._foreach_preview(ctx, node)
        from .foreach_run import run_loop
        node.set_state(RUNNING)
        res = run_loop(node, log=self.log, should_cancel=lambda: self._cancel)
        if res["cancelled"]:
            raise Cancelled()
        statuses = res["status"]
        if statuses and all(s["status"] == "error" for s in statuses):
            first = statuses[0]
            raise ValueError(f"all {len(statuses)} files failed; {first['file']}: {first['error']}")
        node.store(res["outputs"], fp, statuses)
        return node.result

    def _foreach_preview(self, ctx: _Ctx, node: ForEachNode) -> dict:
        """Outputs of a frame that has not been run (or is out of date): the preview file's tables only."""
        from nims.data import TableData
        sub = ctx.loop_ctx(node)
        pv = node.preview
        if not pv:
            raise ValueError("The For-each frame has no files yet: choose a folder or files in its header.")
        name = display_names([pv])[0]
        out = {}
        for o in node.output_nodes():
            if sub.graph.input_link(o, "in") is None:
                out[o.name] = stack_tables([], [], o.name)
                continue
            value = sub.output(o, "out")
            if not isinstance(value, TableData):
                raise EvalError(o, f"got {getattr(value, 'label', type(value).__name__)} data. {o.type_hint}")
            out[o.name] = stack_tables([value], [name], o.name)
        out[STATUS_PORT] = status_table([{"file": name, "status": "preview", "error": "",
                                          "seconds": float("nan"), "path": pv}])
        return out
