"""Free memory held by the steps before finished RAM/Save blocks.

A RAM/Save block that holds an up-to-date result is a checkpoint: the blocks after it start from it
(nims/graph/engine.py). So once it is done, the steps before it no longer need to stay in memory:
the samples of the data blocks feeding it and the cached results of the processors between them.

A block is released only when everything it feeds ends at such a checkpoint (directly or through
other released blocks). Kept: blocks that also feed something else (a block that is not done, a
group, a For-each frame) or feed nothing (a processor being tuned with a viewer), RAM/Save results
themselves, and data that has no file to load again from. Released values come back by themselves
when needed: data blocks load their file again, processors recompute.
"""
from __future__ import annotations

import os

from .cache import OutputCache, estimate_bytes
from .model import DONE, CurrentFileNode, DataNode, Graph, GroupNode, Node, ProcessorNode, SinkNode


def is_checkpoint(node: Node) -> bool:
    """A finished RAM/Save block that holds its result (in memory or in its file)."""
    return (isinstance(node, SinkNode) and node.state == DONE
            and (node.result is not None or node.has_file))


def releasable(graph: Graph) -> list[Node]:
    """Data / processor blocks of `graph` (and of the groups in it) whose every use ends at a checkpoint."""
    memo: dict[str, bool] = {}

    def covered(n: Node) -> bool:
        if n.id not in memo:
            memo[n.id] = False  # cycle guard
            links = graph.output_links(n)
            memo[n.id] = bool(links) and all(_ends_at_checkpoint(graph.nodes[l.dst]) for l in links)
        return memo[n.id]

    def _ends_at_checkpoint(dst: Node) -> bool:
        if isinstance(dst, SinkNode):
            return is_checkpoint(dst)
        return isinstance(dst, ProcessorNode) and covered(dst)

    out = [n for n in graph.nodes.values()
           if isinstance(n, (DataNode, ProcessorNode)) and not isinstance(n, CurrentFileNode) and covered(n)]
    for n in graph.nodes.values():
        if isinstance(n, GroupNode):
            out.extend(releasable(n.inner))
    return out


def release(root: Graph, cache: OutputCache | None = None, engine=None) -> dict:
    """Unload / drop what `releasable` finds. Returns {"data": n, "results": n, "bytes": n}."""
    freed = {"data": 0, "results": 0, "bytes": 0}
    for node in releasable(root):
        if isinstance(node, DataNode):
            # data set in memory by a script has no file to come back from
            if node.data is not None and node.path and os.path.exists(node.path):
                freed["bytes"] += estimate_bytes(node.data)
                node.unload()
                freed["data"] += 1
        elif cache is not None and engine is not None:
            try:
                size = cache.discard(engine.fingerprint(root, node))
            except Exception:  # a block that cannot be fingerprinted holds nothing cached
                continue
            if size is not None:
                freed["bytes"] += size
                freed["results"] += 1
    return freed


def format_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"
