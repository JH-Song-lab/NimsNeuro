"""Pull-based pipeline execution with fingerprint caching.

Running a target (usually a RAM/Save block) pulls values through its upstream chain.

Reuse, from cheapest to most expensive:
  1. RAM/Save blocks that hold a result (checkpoints). Blocks downstream start from what such a
     block holds, so nothing above it is loaded or run, even when the pipeline above it changed
     since (the block then shows as out of date; running the block itself refreshes it, and Run all
     runs it before the blocks below it). A Save block without an input passes on its saved file.
  2. The fingerprint cache (nims/framework/graph/cache.py): any block whose parameters and upstream are
     unchanged returns its previous result instead of recomputing.
  3. Otherwise the block runs; raw data blocks load their file only at this point.

commit=False ("preview", used by live windows) computes values without writing into RAM/Save
blocks; a normal Run commits.

For-each frames (nims/framework/graph/nodes/foreach_node.py): blocks inside a frame are evaluated on the
frame's preview file (the "Current file" block is a data block whose path is the preview file), and
Save blocks there fill their path template ({name}, {folder}, ...) from that file. Computing the
frame itself runs the loop over every file (nims/framework/graph/foreach_run.py, worker processes) on a commit
run; in preview mode the frame outputs its last loop result if it is current, else the preview
file's tables only.
"""
from __future__ import annotations

import hashlib
import json
import os

from nims.framework.core import code_approval, memory_guard
from nims.framework.core import params as P
from nims.framework.core.memory_guard import format_bytes
from nims.framework.datatype import lazy as lazy_module
from nims.framework.core.run_control import Cancelled, RunControl, control
from nims.framework.core.warnings import collect
from nims.framework.datatype.lazy import ComputedArray, files_exist, has_lazy, lazy_bytes, materialize

from .cache import OutputCache, estimate_bytes
from .model import (DONE, ERROR, IDLE, RUNNING, CurrentFileNode, DataNode, ForEachNode, Graph, GroupInputNode,
                    GroupNode, GroupOutputNode, LoopOutputNode, Node, ProcessorNode, SinkNode)
from .nodes.foreach_node import STATUS_PORT, display_names, loop_vars, resolve_template, stack_tables, status_table


def _rank(graph: Graph) -> dict[str, int]:
    """Execution order of every block, the blocks inside a group before the group itself."""
    rank: dict[str, int] = {}

    def walk(g: Graph):
        for n in g.topo_order():
            if isinstance(n, GroupNode):
                walk(n.inner)
            rank[n.id] = len(rank)

    walk(graph)
    return rank


class EvalError(Exception):
    def __init__(self, node: Node, message: str):
        super().__init__(f"{node.title}: {message}")
        self.node = node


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
            targets = frame.sweep_targets()
            sweeping = bool(targets) and all(targets)
            own = tuple(getattr(n.params, f.name) for n, f in targets) if sweeping else None   # the blocks' values
            vars_ = None
            if frame.mode == ForEachNode.NONE:
                vars_ = loop_vars(None, 1, own, sweeping=sweeping)
            elif pv:
                keys = [os.path.normcase(f) for f in frame.resolved_files()]
                index = keys.index(os.path.normcase(pv)) + 1 if os.path.normcase(pv) in keys else 1
                vars_ = loop_vars(pv, index, own, sweeping=sweeping)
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
            f = self.engine.sink_fp(self, node)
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
        self.should_cancel = lambda: False   # an outside stop flag too (the Live session's), read with cancelled()
        self._reads: dict[str, object] = {}  # samples read from files during this run / evaluation, shared

    def cancel(self):
        self._cancel = True

    def cancelled(self) -> bool:
        return self._cancel or bool(self.should_cancel())

    # public ---------------------------------------------------------------
    def run(self, graph: Graph, targets: list[Node] | None = None, commit: bool | None = None) -> list[EvalError]:
        """Evaluate targets (default: every RAM/Save block, including inside groups).

        Returns the list of errors; one failing branch does not stop the others.
        """
        self._cancel = False
        self._reads = {}
        if commit is not None:
            self.commit = commit
        ctx = _Ctx(self, graph)
        errors: list[EvalError] = []
        for ctx_, node in self._targets(ctx, targets):
            try:
                if node.id in ctx_.memo:
                    continue
                if isinstance(node, SinkNode):
                    held, current = self._held(ctx_, node, target=True)
                    if held == "file" and current:  # up to date on disk: no need to read it back
                        if node.state != DONE:
                            node.set_state(DONE)
                        continue
                ctx_.memo[node.id] = self._compute(ctx_, node, target=True)
            except EvalError as e:
                errors.append(e)
                self.log(f"[error] {e}")
            except Cancelled:
                self.log("[cancelled] run stopped")
                break
        return errors

    def evaluate(self, graph: Graph, node: Node, inputs: bool = True, outputs: bool = True,
                 keep_lazy: bool = False) -> dict:
        """Values around one block: {"inputs": {port: value}, "outputs": {port: value}}.

        Used by live windows. Samples still in files are read first (memory checked) unless keep_lazy (a window
        that reads only what it shows). Raises EvalError if something upstream fails.
        """
        self._cancel = False
        self._reads = {}
        ctx = self._ctx_for(_Ctx(self, graph), node)
        res = {"inputs": {}, "outputs": {}, "fingerprint": ctx.fp(node)}
        if inputs:
            for port in node.inputs():
                if ctx.graph.input_link(node, port) is not None:
                    value = ctx.input(node, port)
                    res["inputs"][port] = value if keep_lazy else self._read_for(node, ctx.input_fp(node, port), value)
        if outputs and node.outputs():
            if node.id not in ctx.memo:
                ctx.memo[node.id] = self._compute(ctx, node)
            res["outputs"] = dict(ctx.memo[node.id])
            if not keep_lazy:
                fp = ctx.fp(node)
                res["outputs"] = {p: self._read_for(node, _hash(fp, p), v) for p, v in res["outputs"].items()}
        return res

    def _read_for(self, node: Node, fp: str, value):
        try:
            return self._read_shared(fp, value)
        except memory_guard.NotEnoughMemory as e:
            raise EvalError(node, str(e)) from e

    def fingerprint(self, graph: Graph, node: Node) -> str:
        return self._ctx_for(_Ctx(self, graph), node).fp(node)

    def _targets(self, ctx: _Ctx, targets):
        if targets is not None:
            # upstream first, so a RAM/Save block is refreshed before the blocks that start from it
            rank = _rank(ctx.graph)
            for t in sorted(targets, key=lambda n: rank.get(n.id, len(rank))):
                c = self._ctx_for(ctx, t)
                if isinstance(t, GroupNode):  # its RAM/Save blocks inside, then its outputs
                    yield from self._targets(c.group_ctx(t), None)
                yield c, t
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
    def _compute(self, ctx: _Ctx, node: Node, target: bool = False) -> dict:
        """Outputs of `node`. target=True: the block is being run itself (not pulled by a block below).
        The types of the outputs are kept on the node (node.out_types: port -> type, not saved) so the canvas
        can colour a link by what actually flows through it (e.g. a Python block's "any data" output)."""
        if self.cancelled():
            raise Cancelled()
        try:
            outs = self._dispatch(ctx, node, target)
        except Cancelled:
            if node.state == RUNNING:
                at = f" at {round(node.run_progress * 100)}%" if node.run_progress is not None else ""
                self.log(f"[cancelled] {node.title}{at}")
                node.set_state(IDLE)
            raise
        except EvalError:
            if node.state == RUNNING:
                node.set_state(IDLE)
            raise
        except Exception as e:  # error raised by this node itself
            node.set_state(ERROR, f"{type(e).__name__}: {e}")
            raise EvalError(node, f"{type(e).__name__}: {e}") from e
        types = {k: type(v) for k, v in (outs or {}).items() if v is not None}
        if types != getattr(node, "out_types", None):
            node.out_types = types    # known only now (its "done" went out before): the canvas recolours its links
            if node.graph is not None:
                node.graph.emit("node_types", node=node)
        return outs

    def _dispatch(self, ctx: _Ctx, node: Node, target: bool) -> dict:
        if isinstance(node, DataNode):
            self._data(node)
            return node.values()   # {"out": data}, or one port per output (e.g. per sampling rate)
        if isinstance(node, SinkNode):
            return {"out": self._sink(ctx, node, target)}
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

    def _data(self, node: DataNode):
        if node.file_changed():   # the fingerprint already names the new file: never pass on the old samples
            self.log(f"{node.path} changed on disk: reading it again")
            node.unload()
        if node.data is None:
            node.set_state(RUNNING)
            self.log(f"loading {node.path}")
            node.load()
        return node.data

    # RAM / Save blocks ----------------------------------------------------------------
    @staticmethod
    def _held(ctx: _Ctx, node: SinkNode, target: bool = False) -> tuple[str | None, bool]:
        """What a RAM/Save block can pass on without running anything above it, and whether that is
        up to date: ("memory" | "file" | None, current).

        A file counts once this block wrote it, or when the block has no input (then the file is its
        only source). An out-of-date result is still passed on to the blocks below (checkpoint), but
        not when the block itself is run (target: refresh it) or inside a For-each frame (each file
        needs its own value)."""
        connected = ctx.graph.input_link(node, "in") is not None
        if node.result is not None:
            held = "memory"
        elif node.has_file and (not connected or node.result_fp is not None or node.state == DONE):
            held = "file"
        else:
            return None, False
        # current: made from what is connected now. The fingerprint decides when the block knows it (a recording
        # that changed on disk leaves the block "done" but changes the input's fingerprint); else its state does
        if not connected or (node.result_fp == ctx.input_fp(node, "in") if node.result_fp is not None
                             else node.state == DONE):
            return held, True
        if target or ctx.loop_vars is not None:
            return None, False
        return held, False

    def sink_fp(self, ctx: _Ctx, node: SinkNode) -> str:
        """Fingerprint of what a RAM/Save block passes on: what it holds, else its input."""
        held, _ = self._held(ctx, node)
        if held is None:
            return ctx.input_fp(node, "in") if ctx.graph.input_link(node, "in") else _hash("sink", node.id)
        if node.result_fp is not None:
            return node.result_fp
        if held == "file":
            st = os.stat(node.path)
            return _hash("file", node.path, st.st_size, st.st_mtime_ns)
        return _hash("held", node.id, id(node.result))

    def _sink(self, ctx: _Ctx, node: SinkNode, target: bool = False):
        held, current = self._held(ctx, node, target)
        if held is not None:
            if current and node.state != DONE:
                node.set_state(DONE)
            return node.result if held == "memory" else node.load_saved()
        if ctx.graph.input_link(node, "in") is None:
            what = "its file does not exist yet" if node.mode == SinkNode.SAVE else "it holds no result"
            raise ValueError(f"No input is connected and {what}. Connect an input and run it.")
        fp_in = ctx.input_fp(node, "in")
        value = ctx.input(node, "in")
        if not self.commit:  # preview: pass the value through without storing/writing
            return value
        node.set_state(RUNNING)
        if ctx.loop_vars is not None and node.mode == SinkNode.SAVE:  # inside a For-each frame
            if not ctx.loop_vars:
                raise ValueError("The For-each frame has no files yet: choose a folder or files in its header.")
            written = node.store(value, fp_in, path=resolve_template(node.path, ctx.loop_vars))
            self.log(f"saved {written}")
            return value
        before = node.result_fp
        node.store(value, fp_in)
        if node.mode == SinkNode.SAVE:
            self.log(f"saved {node.path}")
        elif node.disk:
            value = node.result   # the blocks below use the copy on disk: the one in memory can go
            self.log(f"kept {node.title} on disk ({format_bytes(node.disk_bytes)})")
        elif node.graph is not None and self._crowds_memory(value):
            node.graph.emit("ram_too_big", node=node)
        ctx.fps[node.id] = fp_in
        if before != fp_in and node.graph is not None:
            # the blocks below started from the old result: they are out of date now
            node.graph.invalidate_from(node, include_self=False)
            node.graph.emit("result_changed", node=node)
        return value

    @staticmethod
    def _crowds_memory(value) -> bool:
        """A large result held in memory while the computer's free memory is below the part kept free."""
        if estimate_bytes(value) < memory_guard.SMALL:
            return False
        free = memory_guard.free_ram()
        return free is not None and free < memory_guard.reserve()

    def _processor(self, ctx: _Ctx, node: ProcessorNode):
        spec = node.spec
        if spec is None:
            raise EvalError(node, node.error or "unknown processor")
        code_approval.check(node)   # code someone else wrote runs only after this PC's user approved it
        fp = ctx.fp(node) if self.cache is not None else None
        if fp is not None:
            hit = self.cache.get(fp)
            if hit is not None and not files_exist(hit[0]):   # its input copy on disk was deleted since
                self.cache.discard(fp)
                hit = None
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
        for base in spec.grouped():   # {group: {port: value}}
            inputs[base] = {g: {p: ctx.input(node, p) for p in ports}
                            for g, ports in node.grouped_ports(base).items()}
        for port in sorted(node.disk_inputs & set(inputs)):   # |▶ disk input: computed once, read from a copy
            value = inputs[port]
            if value is not None and isinstance(getattr(value, "data", None), ComputedArray):
                node.set_state(RUNNING)
                self.log(f"{node.title}: copying input '{port}' to disk")
                with control(RunControl(self.cancelled, node.set_run_progress)):
                    inputs[port] = node.disk_copy(port, ctx.input_fp(node, port), value)
        memory_guard.require(self._need(spec, node.params, inputs), node.title)
        if not spec.lazy:   # the block takes numpy arrays: read what is still in files first
            inputs = self._read_inputs(ctx, node, inputs)
        node.set_state(RUNNING)
        self.log(f"running {node.title}")
        with collect() as w, control(RunControl(self.cancelled, node.set_run_progress)):
            out = spec.run(node.params, inputs)
        node.warnings = list(w.messages)
        for msg in w.messages:
            self.log(f"[warning] {node.title}: {msg}")
        missing = set(node.outputs()) - set(out)
        if missing:
            raise ValueError(f"processor did not return outputs {sorted(missing)}")
        if fp is not None and not self.cache.put(fp, (out, list(node.warnings))):
            msg = (f"This result ({format_bytes(estimate_bytes(out))}) is bigger than the result cache "
                   f"({format_bytes(self.cache.budget)}), so it is not kept and is computed again whenever a block "
                   f"below needs it. Put a RAM block right after this block to keep it.")
            node.warnings.append(msg)
            self.log(f"[warning] {node.title}: {msg}")
        node.set_state(DONE)
        return out

    # samples still in files (nims/framework/datatype/lazy.py) -----------------------------------------------
    @staticmethod
    def _need(spec, params, inputs: dict) -> int:
        """Bytes the block needs: its own estimate (memory=), else 3 × its inputs; + the part still in files when
        the engine reads it first (a block that is not lazy)."""
        in_files = lazy_bytes(inputs)
        # reading: the samples, and one piece of the file at a time on its way in (lazy.read)
        read = 0 if spec.lazy else in_files + min(in_files, lazy_module.BLOCK_BYTES)
        if spec.memory is not None:
            try:
                return int(spec.memory(params, inputs) or 0) + read
            except Exception:   # inputs it cannot size (wrong type, empty, fs 0): the block says what is wrong
                pass
        return 3 * (estimate_bytes(inputs) + in_files) + read

    def _read_inputs(self, ctx: _Ctx, node: Node, inputs: dict) -> dict:
        out = {}
        for port, value in inputs.items():
            if isinstance(value, list):   # variadic: one value per port
                out[port] = [self._read_shared(ctx.input_fp(node, p), v)
                             for p, v in zip(node.variadic_ports(port), value)]
            elif isinstance(value, dict):   # grouped: {group: {port: value}}
                out[port] = {g: {p: self._read_shared(ctx.input_fp(node, p), v) for p, v in ports.items()}
                             for g, ports in value.items()}
            else:
                out[port] = self._read_shared(ctx.input_fp(node, port), value) if value is not None else None
        return out

    def _read_shared(self, fp: str, value):
        """`value` with its samples read from the file; read once for every block that gets the same value
        (during this run, and later too while it stays in the result cache)."""
        if not has_lazy(value):
            return value
        key = _hash(fp, "read")
        hit = self._reads.get(key)
        if hit is None and self.cache is not None:
            hit = self.cache.get(key)
        if hit is None:
            hit = materialize(value)
            if self.cache is not None:
                self.cache.put(key, hit)
        self._reads[key] = hit
        return hit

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
        sweep = [(a["node"], a["param"], [repr(v) for v in a["values"]]) for a in frame.sweep] if frame.sweep else None
        return _hash(outs, sorted(saves), sweep, frame.mode == ForEachNode.NONE)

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
        res = run_loop(node, log=self.log, should_cancel=self.cancelled)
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
        from nims.framework.datatype import TableData
        sub = ctx.loop_ctx(node)
        pv = node.preview
        no_files = node.mode == ForEachNode.NONE
        if not pv and not no_files:
            raise ValueError("The For-each frame has no files yet: choose a folder or files in its header.")
        name = "run1" if no_files else display_names([pv])[0]
        key = "run" if no_files else "file"
        targets = node.sweep_targets()   # with a sweep: the blocks' own values while editing
        columns = [c for c in node.sweep_columns() if c] if targets and all(targets) else []
        values = tuple(getattr(n.params, f.name) for n, f in targets) if columns else ()
        out = {}
        for o in node.output_nodes():
            if sub.graph.input_link(o, "in") is None:
                out[o.name] = stack_tables([], [], o.name, columns, key=key)
                continue
            table = sub.output(o, "out")
            if not isinstance(table, TableData):
                raise EvalError(o, f"got {getattr(table, 'label', type(table).__name__)} data. {o.type_hint}")
            out[o.name] = stack_tables([table], [name], o.name, columns, [values], key=key)
        row = {"file": name, "status": "preview", "error": "", "seconds": float("nan"), "path": pv}
        row.update(zip(columns, values))
        out[STATUS_PORT] = status_table([row], columns, key=key)
        return out
