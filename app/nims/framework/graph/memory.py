"""Free memory held by the steps before finished RAM/Save blocks.

A RAM/Save block that holds an up-to-date result is a checkpoint: the blocks after it start from it
(nims/framework/graph/engine.py). So once it is done, the steps before it no longer need to stay in memory:
the samples of the data blocks feeding it and the cached results of the processors between them.

A block is released only when everything it feeds ends at such a checkpoint (directly or through
other released blocks). Kept: blocks that also feed something else (a block that is not done, a
group, a For-each frame) or feed nothing (a processor being tuned with a viewer), RAM/Save results
themselves, data that has no file to load again from, and whatever an open window still pulls from
(`pulled_by`). Released values come back by themselves when needed: data blocks load their file
again, processors recompute.

Open windows use RAM/Save blocks as checkpoints too (nims/framework/graph/live.py): a window below a RAM/Save
block that is empty or out of date fills it first (`to_fill`), then the steps before it are released.

held() / clear_held(): what chosen blocks keep in memory (right-click ▸ Clear from memory): a processor's cached
results, a RAM/Save block's or For-each frame's result, a data block's loaded samples (when its file can load
them again); a group counts what the blocks inside it keep.

RAM blocks with Keep on disk hold their result in the cache folder, not in memory: they are listed as "disk" with
the size of their files, and Clear deletes the files (nims/framework/graph/disk_cache.py).

summary() / overview(): the whole workspace, for the status bar and its memory panel. An object held twice (a RAM
block keeps the very result a processor has in the cache) is counted once in the totals. "Earlier results" are
cached results of settings no block uses now (e.g. thresholds tried before); clear_earlier() drops them.
"""
from __future__ import annotations

import os

from .cache import OutputCache, estimate_bytes
from .model import (DONE, CurrentFileNode, DataNode, ForEachNode, Graph, GroupInputNode, GroupNode, Node,
                    ProcessorNode, SinkNode)
from .nodes.foreach_node import has_placeholder, inside_loop


def is_checkpoint(node: Node) -> bool:
    """A finished RAM/Save block that holds its result (in memory or in its file)."""
    return (isinstance(node, SinkNode) and node.state == DONE
            and (node.result is not None or node.has_file))


def pulled_by(nodes) -> set[str]:
    """Ids of the blocks whose values `nodes` (open windows' blocks) pull, the nodes included."""
    return set(_pulled(nodes))


def _pulled(nodes) -> dict[str, Node]:
    """The walk goes up the links, out of groups through their inputs and into groups through their
    outputs, and stops at checkpoints: nothing above a RAM/Save block that holds an up-to-date
    result is pulled."""
    seen: dict[str, Node] = {}
    stack = list(nodes)
    while stack:
        n = stack.pop()
        g = n.graph
        if n.id in seen or g is None:
            continue
        seen[n.id] = n
        if isinstance(n, SinkNode) and is_checkpoint(n):
            continue
        stack.extend(g.nodes[l.src] for l in g.links.values() if l.dst == n.id and l.src in g.nodes)
        if isinstance(n, GroupNode):
            stack.extend(n.output_nodes())
        if isinstance(n, GroupInputNode) and g.parent is not None and g.parent.graph is not None:
            outer = g.parent.graph
            link = outer.input_link(g.parent, n.name)
            if link is not None and link.src in outer.nodes:
                stack.append(outer.nodes[link.src])
    return seen


def fillable(node: Node) -> bool:
    """A RAM/Save block a window may fill by itself: connected, outside For-each frames (one value
    per file there), and for Save a fixed file path."""
    if not isinstance(node, SinkNode) or node.graph is None or node.graph.input_link(node, "in") is None:
        return False
    if inside_loop(node) is not None:
        return False
    return node.mode == SinkNode.RAM or (bool(node.path) and not has_placeholder(node.path))


def to_fill(node: Node) -> list[SinkNode]:
    """RAM/Save blocks above `node` (or `node` itself) that are empty or out of date, up to the
    nearest checkpoint on every path. Filling them (upstream first) makes them the checkpoints."""
    return [n for n in _pulled([node]).values() if fillable(n) and not is_checkpoint(n)]


def releasable(graph: Graph, keep: set[str] | frozenset = frozenset()) -> list[Node]:
    """Data / processor blocks of `graph` (and of the groups in it) whose every use ends at a checkpoint.
    Blocks whose id is in `keep` (pulled by open windows) are not released."""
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
           if isinstance(n, (DataNode, ProcessorNode)) and not isinstance(n, CurrentFileNode)
           and n.id not in keep and covered(n)]
    for n in graph.nodes.values():
        if isinstance(n, GroupNode):
            out.extend(releasable(n.inner, keep))
    return out


def release(root: Graph, cache: OutputCache | None = None, engine=None,
            keep: set[str] | frozenset = frozenset()) -> dict:
    """Unload / drop what `releasable` finds. Returns {"data": n, "results": n, "bytes": n}."""
    freed = {"data": 0, "results": 0, "bytes": 0}
    for node in releasable(root, keep):
        if isinstance(node, DataNode):
            # data set in memory by a script has no file to come back from
            if node.data is not None and node.path and os.path.exists(node.path):
                freed["bytes"] += estimate_bytes(node.held())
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


def expand_groups(nodes) -> list[Node]:
    """The nodes, with the blocks inside the groups among them (each once)."""
    out, seen = [], set()
    for n in nodes:
        for m in ([n] + list(n.inner.iter_all()) if isinstance(n, GroupNode) else [n]):
            if m.id not in seen:
                seen.add(m.id)
                out.append(m)
    return out


def _fingerprints(root: Graph, node: Node) -> set[str]:
    """Cache keys a processor's results can have: from a Run (committing) and from Live (preview)."""
    from .engine import Engine
    fps = set()
    for commit in (True, False):
        try:
            fps.add(Engine(log=lambda *_: None, commit=commit).fingerprint(root, node))
        except Exception:  # e.g. inside a For-each frame: its results are not in this cache
            pass
    return fps


def held(root: Graph, nodes, cache: OutputCache | None = None) -> list[tuple[Node, int]]:
    """[(block, bytes it keeps in memory)] for the chosen blocks that keep something (see the module docstring)."""
    out = []
    for n in expand_groups(nodes):
        size = 0
        if isinstance(n, DataNode) and not isinstance(n, CurrentFileNode):
            if n.data is not None and n.path and os.path.exists(n.path):
                size = estimate_bytes(n.held())
        elif isinstance(n, SinkNode) and n.disk_dir:
            size = n.disk_bytes
        elif isinstance(n, (SinkNode, ForEachNode)):
            if n.result is not None:
                size = estimate_bytes(n.result)
        elif isinstance(n, ProcessorNode):
            size = sum(cache.size_of(fp) or 0 for fp in _fingerprints(root, n)) if cache is not None else 0
            n._held_kind = "cache"
            if not size and n.disk_bytes:   # only its input copies on disk
                size, n._held_kind = n.disk_bytes, "disk"
        if size:
            out.append((n, size))
    return out


def held_bytes(root: Graph, nodes, cache: OutputCache | None = None) -> int:
    """Bytes the chosen blocks hold in memory (results kept on disk not counted)."""
    return sum(size for n, size in held(root, nodes, cache) if kind_of(n) != "disk")


def clear_held(root: Graph, nodes, cache: OutputCache | None = None) -> dict:
    """Drop what the chosen blocks keep in memory. Returns {"blocks": n, "bytes": n}. It comes back when needed:
    data blocks load their file again, processors and RAM blocks compute again."""
    freed = {"blocks": 0, "bytes": 0}
    for n, size in held(root, nodes, cache):
        if isinstance(n, DataNode):
            n.unload()
        elif isinstance(n, ProcessorNode):
            for fp in _fingerprints(root, n):
                if cache is not None:
                    cache.discard(fp)
            n.drop_disk_copies()
        else:
            n.clear()
        freed["blocks"] += 1
        freed["bytes"] += size
    return freed


KIND_LABEL = {"data": "loaded data", "cache": "cached result", "result": "RAM / Save result",
              "loop": "For-each results", "disk": "kept on disk (RAM result / input copy)"}


def kind_of(node: Node) -> str:
    if isinstance(node, DataNode):
        return "data"
    if isinstance(node, ProcessorNode):
        return getattr(node, "_held_kind", "cache")   # set by held(): its cached results, or its input copies
    if isinstance(node, SinkNode) and node.disk_dir:
        return "disk"
    return "loop" if isinstance(node, ForEachNode) else "result"


def _value_ids(entry) -> set[int]:
    """Ids of the data objects in one cache entry (the engine stores (outputs, warnings))."""
    outputs = entry[0] if isinstance(entry, tuple) else entry
    return {id(v) for v in (outputs or {}).values()} if isinstance(outputs, dict) else set()


def summary(root: Graph, cache: OutputCache | None = None) -> dict:
    """Bytes held now: {"cache", "results", "data", "held"} in memory (cheap: no fingerprints; each object counted
    once), and "disk": the files of RAM results kept on disk."""
    entries = cache.entries() if cache is not None else []
    seen = set().union(*(_value_ids(out) for _fp, out, _size in entries)) if entries else set()
    out = {"cache": sum(size for _fp, _out, size in entries), "results": 0, "data": 0, "disk": 0}
    for n in root.iter_all():
        if isinstance(n, ProcessorNode) and n.disk_bytes:
            out["disk"] += n.disk_bytes
        if isinstance(n, DataNode) and not isinstance(n, CurrentFileNode):
            value, key = n.held(), "data"
        elif isinstance(n, (SinkNode, ForEachNode)):
            value, key = n.result, "results"
            if isinstance(n, SinkNode) and n.disk_dir:
                out["disk"] += n.disk_bytes
        else:
            continue
        if value is not None and id(value) not in seen:
            seen.add(id(value))
            out[key] += estimate_bytes(value)
    out["held"] = out["cache"] + out["results"] + out["data"]
    return out


def overview(root: Graph, cache: OutputCache | None = None) -> dict:
    """{"blocks": [(block, kind, bytes)] biggest first, "earlier": bytes of cached results no block uses now,
    "summary": summary()}. kind: "data", "cache", "result", "loop" (KIND_LABEL)."""
    blocks = sorted(((n, kind_of(n), size) for n, size in held(root, list(root.iter_all()), cache)),
                    key=lambda item: -item[2])
    used = _current_fps(root) if cache is not None else set()
    earlier = sum(size for fp, _out, size in (cache.entries() if cache is not None else []) if fp not in used)
    return {"blocks": blocks, "earlier": earlier, "summary": summary(root, cache)}


def _current_fps(root: Graph) -> set[str]:
    fps = set()
    for n in root.iter_all():
        if isinstance(n, ProcessorNode):
            fps |= _fingerprints(root, n)
    return fps


def clear_earlier(root: Graph, cache: OutputCache) -> int:
    """Drop the cached results of settings no block uses now. Returns the bytes freed."""
    used = _current_fps(root)
    return sum(cache.discard(fp) or 0 for fp, _out, _size in cache.entries() if fp not in used)


def format_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"
