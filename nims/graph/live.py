"""Live session (Qt-free): windows subscribe to blocks and get recomputed values when the
pipeline upstream of them changes.

The GUI wraps this in nims/gui/live_controller.py (worker thread + debounce + Live mode switch).
Values are computed in preview mode (commit=False) through the shared fingerprint cache, so a
parameter tweak only recomputes the changed block and what lies downstream of it.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Callable

from .cache import OutputCache
from .engine import Engine, EvalError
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
    def __init__(self, root: Graph, cache: OutputCache | None = None, log=lambda *_: None):
        self.root = root
        self.cache = cache if cache is not None else OutputCache()
        self.engine = Engine(log=log, cache=self.cache, commit=False)
        self.subs: dict[int, Subscription] = {}

    def subscribe(self, sub: Subscription) -> Subscription:
        self.subs[sub.id] = sub
        return sub

    def unsubscribe(self, sub: Subscription | int):
        self.subs.pop(sub if isinstance(sub, int) else sub.id, None)

    def affected(self, changed: Node) -> list[Subscription]:
        return [s for s in self.subs.values() if s.node.graph is not None and affects(changed, s.node)]

    def compute(self, sub: Subscription) -> dict:
        """Evaluate one subscription now (call from a worker thread). Raises EvalError."""
        res = self.engine.evaluate(self.root, sub.node, inputs=sub.inputs, outputs=sub.outputs)
        sub.last_fp = res.get("fingerprint")
        return res

    def is_current(self, sub: Subscription) -> bool:
        try:
            return sub.last_fp is not None and self.engine.fingerprint(self.root, sub.node) == sub.last_fp
        except Exception:
            return False


__all__ = ["LiveSession", "Subscription", "affects", "EvalError"]
