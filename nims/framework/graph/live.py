"""Live session (Qt-free): windows subscribe to blocks and get recomputed values when the
pipeline upstream of them changes.

The GUI wraps this in nims/framework/gui/live_controller.py (worker thread + debounce + Live mode switch).
Values are computed in preview mode (commit=False) through the shared fingerprint cache, so a
parameter tweak only recomputes the changed block and what lies downstream of it.

RAM/Save blocks are checkpoints for windows too (auto_fill): before a window's values are computed,
the RAM/Save blocks above it that are empty or out of date are filled (a normal committing run of just
those blocks), then the steps before them are released from memory (nims/framework/graph/memory.py) unless an
open window still pulls from them. From then on the window starts from the RAM/Save block, until
something above it changes: that makes the block out of date, and the next computation fills it again.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Callable

from . import memory
from .cache import OutputCache
from .engine import Cancelled, Engine, EvalError
from .model import Graph, Node

_ids = itertools.count(1)


@dataclass
class Subscription:
    node: Node
    on_result: Callable[[dict], None]      # {"inputs": {...}, "outputs": {...}, "fingerprint": str}
    on_error: Callable[[str], None] = lambda msg: None
    on_stale: Callable[[], None] = lambda: None   # upstream changed but not recomputed (Live off)
    inputs: bool = True
    outputs: bool = True
    keep_lazy: bool = False                # the window reads only what it shows from files (no full read first)
    id: int = field(default_factory=lambda: next(_ids))
    last_fp: str | None = None


def _ancestors(node: Node) -> list[Node]:
    """The node followed by the group blocks that contain it (innermost first)."""
    chain = [node]
    g = node.graph
    while g is not None and g.parent is not None:
        chain.append(g.parent)
        g = g.parent.graph
    return chain


def affects(changed: Node, target: Node) -> bool:
    """Would a change at `changed` alter the values seen by `target`?"""
    if changed is target:
        return True
    # compare in every enclosing graph: changed (or its group) upstream of target (or its group)
    for c in _ancestors(changed):
        for t in _ancestors(target):
            g = t.graph
            if g is not None and c.graph is g and (c.id == t.id or c.id in g.upstream(t)):
                return True
    # a change of a group (or a For-each frame: its preview file) affects the targets inside it
    t_chain = _ancestors(target)
    if getattr(changed, "inner", None) is not None and changed in t_chain[1:]:
        return True
    return False


class LiveSession:
    def __init__(self, root: Graph, cache: OutputCache | None = None, log=lambda *_: None,
                 auto_fill: bool = True):
        self.root = root
        self.cache = cache if cache is not None else OutputCache()
        self.engine = Engine(log=log, cache=self.cache, commit=False)
        self.engine.should_cancel = lambda: self._cancelled
        self.auto_fill = auto_fill
        self.can_fill: Callable[[], bool] = lambda: True  # False while a Run is writing the same blocks
        self.on_message: Callable[[str], None] = lambda msg: None  # what auto_fill did, for the log
        self.subs: dict[int, Subscription] = {}
        self._cancelled = False

    def cancel(self):
        """Stop the computation running now (from another thread): compute() raises Cancelled."""
        self._cancelled = True

    def subscribe(self, sub: Subscription) -> Subscription:
        self.subs[sub.id] = sub
        return sub

    def unsubscribe(self, sub: Subscription | int):
        self.subs.pop(sub if isinstance(sub, int) else sub.id, None)

    def affected(self, changed: Node) -> list[Subscription]:
        return [s for s in self.subs.values() if s.node.graph is not None and affects(changed, s.node)]

    def compute(self, sub: Subscription) -> dict:
        """Evaluate one subscription now (call from a worker thread). Raises EvalError, or Cancelled when
        cancel() was called meanwhile."""
        self._cancelled = False
        if self.auto_fill and self.can_fill():
            self.fill_checkpoints(sub.node)
        if self._cancelled:
            raise Cancelled()
        res = self.engine.evaluate(self.root, sub.node, inputs=sub.inputs, outputs=sub.outputs,
                                   keep_lazy=sub.keep_lazy)
        sub.last_fp = res.get("fingerprint")
        return res

    def fill_checkpoints(self, node: Node) -> list[Node]:
        """Fill the RAM/Save blocks above `node` that are empty or out of date, then release the steps
        before them. Returns the blocks filled. A block that fails is left as it is (the window's own
        computation reports the error)."""
        targets = memory.to_fill(node)
        if not targets:
            return []
        steps: list[str] = []
        fill = Engine(log=steps.append, cache=self.cache, commit=True)
        fill.should_cancel = lambda: self._cancelled
        errors = fill.run(self.root, targets)
        if self._cancelled:
            return []
        failed = {e.node.id for e in errors}
        filled = [t for t in targets if t.id not in failed and memory.is_checkpoint(t)]
        if not filled:
            return []
        keep = memory.pulled_by([s.node for s in self.subs.values() if s.node.graph is not None])
        freed = memory.release(self.root, self.cache, Engine(log=lambda *_: None), keep=keep)
        names = ", ".join(t.title for t in filled)
        msg = f"filled {names} for the window on {node.title}"
        if freed["data"] or freed["results"]:
            msg += f"; freed {memory.format_bytes(freed['bytes'])} before it"
        self.on_message(msg)
        return filled

    def is_current(self, sub: Subscription) -> bool:
        try:
            return sub.last_fp is not None and self.engine.fingerprint(self.root, sub.node) == sub.last_fp
        except Exception:
            return False


__all__ = ["LiveSession", "Subscription", "affects", "EvalError"]
