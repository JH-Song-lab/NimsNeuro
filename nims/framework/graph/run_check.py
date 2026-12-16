"""Before a Run: will it fit? Memory and disk estimated block by block, so a Run that cannot finish is not started
(and the user hears about every block at once, not after the first ones ran for an hour).

    problems = check_run(root, targets, cache)     # [] when it fits; else one line per block

The blocks a Run computes are those its targets pull (memory.pulled_by: up to RAM / Save blocks that hold a
current result), minus those whose result is in the result cache. In execution order, each gets stand-in inputs
of the estimated size (signals holding no samples: nims/framework/graph/foreach_run.py uses the same walk for a
For-each file) and needs what it declares (@processor(memory=…)), else 3 × its inputs — the same rule the engine
applies when the block runs (nims/framework/core/memory_guard.py). A block whose need is more than the memory that
may be used is reported. RAM blocks with Keep on disk and Save blocks are checked against the free space of their
disk. A block's output is taken as big as its input (as small as its need when it needs less), so the estimate
errs on the safe side; blocks that cannot be estimated are skipped (the engine still checks them when they run).
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass

import numpy as np

from nims.framework.core import memory_guard
from nims.framework.core.memory_guard import format_bytes

from . import disk_cache
from .cache import estimate_bytes


@dataclass
class Est:
    """An estimated value: bytes it takes when read, whether it stays in its file (lazy), its signal shape."""
    bytes: int
    lazy: bool = False
    n_ch: int = 1
    fs: float = 1.0


# signals of a known shape that hold nothing ----------------------------------------------------------------
def stand_in(e: Est):
    from nims.framework.datatype import SignalData
    from nims.framework.datatype.lazy import FileArray
    n = max(1, e.bytes // max(1, e.n_ch * 4))
    data = FileArray("", None, (e.n_ch, n)) if e.lazy else np.broadcast_to(np.float32(0), (e.n_ch, n))
    return SignalData(data=data, fs=e.fs, channels=list(range(1, e.n_ch + 1)))


def signal_shape(path: str, reader: str | None = None) -> tuple[int, int, float] | None:
    """(channels, samples, fs) of a recording from its reader's probe (None when the probe does not tell)."""
    from nims.framework.core.registry import READERS, find_reader
    spec = READERS.get(reader or "") or find_reader(path)
    if spec is None or spec.probe is None or not os.path.exists(path):
        return None
    try:
        info = spec.probe(path) or {}
    except Exception:
        return None
    summary, header = info.get("summary") or {}, info.get("header") or {}
    n_ch, n = summary.get("channels"), header.get("samples")
    if info.get("kind") != "signal" or not n_ch or not n:
        return None
    try:
        fs = float(str(summary.get("fs", "")).split()[0])
    except (ValueError, IndexError):
        fs = 1.0
    return int(n_ch), int(n), fs


def value_est(v) -> Est:
    """Estimate of a value at hand (its arrays in memory + what is still in files)."""
    from nims.framework.datatype.lazy import lazy_bytes
    lb = lazy_bytes(v)
    return Est(estimate_bytes(v) + lb, lb > 0, int(getattr(v, "n_channels", 1) or 1), float(getattr(v, "fs", 1.0) or 1.0))


def file_est(shape: tuple[int, int, float]) -> Est:
    """How a recording of this shape will be held when its data block loads it (lazy.settle)."""
    n_ch, n, fs = shape
    size = n_ch * n * 4
    room = memory_guard.usable()
    return Est(size, room is not None and size > room / 2, n_ch, fs)


def block_estimate(node, ins: list[tuple[str, Est]]) -> tuple[int, Est]:
    """(bytes the processor `node` needs, estimate of its output) for inputs [(port, Est)] (module docstring)."""
    from .engine import Engine
    spec = node.spec
    in_bytes = sum(e.bytes for _p, e in ins)
    first = ins[0][1] if ins else Est(0)
    need = 3 * in_bytes
    inputs = None
    if spec is not None:
        try:
            inputs = {}
            for port, e in ins:
                x = stand_in(e)
                role = spec.port_role(port)
                if role[0] == "variadic":
                    inputs.setdefault(role[1], []).append(x)
                elif role[0] == "grouped":
                    inputs.setdefault(role[1], {}).setdefault(role[2], {})[port] = x
                else:
                    inputs[port] = x
            for port in spec.optional_inputs():
                inputs.setdefault(port, None)
            need = Engine._need(spec, node.params, inputs)   # + what the engine reads first
        except Exception:
            inputs = None
    stream = getattr(spec, "stream", "whole") if spec is not None else "whole"
    told = _told_output(spec, node.params, inputs)
    if told is not None and not (ins and all(e.lazy for _p, e in ins) and stream in ("chunk", "two_pass")):
        return need, Est(told[0], False, told[1] or first.n_ch, told[2] or first.fs)
    if ins and all(e.lazy for _p, e in ins) and stream in ("chunk", "two_pass"):
        out = Est(in_bytes, True, first.n_ch, first.fs)          # computed when read: nothing held
    elif need == 0:
        out = Est(in_bytes, bool(ins) and all(e.lazy for _p, e in ins), first.n_ch, first.fs)
    else:
        out = Est(min(in_bytes, need) if ins else need, False, first.n_ch, first.fs)
    return need, out


def _told_output(spec, params, inputs) -> tuple[int, int, float] | None:
    """(bytes, channels, fs) of the block's result when known: as the block says (@processor(output=…)), or nothing
    for a block giving only tables / events (small next to signals). None: not known (module docstring rule)."""
    from nims.framework.datatype import EventData, TableData
    if spec is None:
        return None
    if spec.output is not None and inputs is not None:
        try:
            told = spec.output(params, inputs)
            return (int(told), 0, 0.0) if np.isscalar(told) else (int(told[0]), int(told[1]), float(told[2]))
        except Exception:
            return None
    try:
        types = list((spec.outputs_fn(params) if spec.outputs_fn else spec.outputs).values())
    except Exception:
        return None
    if types and all(isinstance(t, type) and issubclass(t, (TableData, EventData)) for t in types):
        return 0, 1, 1.0
    return None


# the Run check -----------------------------------------------------------------------------------------------
def _free_disk(path: str) -> int | None:
    p = os.path.abspath(path)
    while p and not os.path.exists(p):
        parent = os.path.dirname(p)
        if parent == p:
            return None
        p = parent
    try:
        return shutil.disk_usage(p).free
    except OSError:
        return None


def check_run(root, targets=None, cache=None) -> list[str]:
    """Problems that would stop the Run of `targets` (None = every RAM / Save block) for lack of memory or disk."""
    from .engine import Engine, _rank
    from .memory import is_checkpoint, pulled_by
    from .model import (DataNode, ForEachNode, GroupInputNode, GroupNode, GroupOutputNode, ProcessorNode,
                        SinkNode)
    if targets is None:
        targets = [n for n in root.iter_all() if isinstance(n, SinkNode)]
    ids = pulled_by(targets)
    rank = _rank(root)
    nodes = sorted((n for n in root.iter_all() if n.id in ids), key=lambda n: rank.get(n.id, 0))
    room = memory_guard.usable()
    out: dict[str, Est] = {}       # block id (+ ":" + port) -> estimate of that output
    problems, disk_need = [], {}
    eng = Engine(log=lambda *_: None, cache=cache)

    def inputs_of(n) -> list[tuple[str, Est]]:
        g = n.graph
        got = []
        for l in g.links.values():
            if l.dst == n.id:
                e = out.get(f"{l.src}:{l.src_port}") or out.get(l.src)
                if e is not None:
                    got.append((l.dst_port, e))
        return got

    for n in nodes:
        if isinstance(n, ForEachNode):   # its own check (files at once) when it runs
            continue
        if isinstance(n, SinkNode) and is_checkpoint(n):
            out[n.id] = value_est(n.result) if n.result is not None else Est(0)
            continue
        if isinstance(n, DataNode):
            if n.data is not None:
                out[n.id] = value_est(n.data)
            else:
                shape = signal_shape(n.path, n.reader)
                if shape is not None:
                    out[n.id] = file_est(shape)
            continue
        ins = inputs_of(n)
        if isinstance(n, GroupInputNode):
            outer = n.graph.parent.graph if n.graph.parent is not None else None
            link = outer.input_link(n.graph.parent, n.name) if outer is not None else None
            if link is not None:
                e = out.get(f"{link.src}:{link.src_port}") or out.get(link.src)
                if e is not None:
                    out[n.id] = e
            continue
        if isinstance(n, GroupOutputNode):
            if ins:
                out[n.id] = ins[0][1]
                out[f"{n.graph.parent.id}:{n.name}"] = ins[0][1]
            continue
        if isinstance(n, GroupNode):
            continue
        if isinstance(n, SinkNode):
            if ins:
                e = ins[0][1]
                out[n.id] = e
                if n.mode == SinkNode.SAVE and n.path:
                    where = os.path.dirname(os.path.abspath(n.path))
                    disk_need[where] = disk_need.get(where, 0) + e.bytes
                elif n.disk:
                    disk_need[disk_cache.root()] = disk_need.get(disk_cache.root(), 0) + e.bytes
            continue
        if not isinstance(n, ProcessorNode) or n.spec is None:
            continue
        if cache is not None:
            try:
                hit = cache.get(eng.fingerprint(root, n))
            except Exception:
                hit = None
            if hit is not None:   # computed before with these settings: not run again
                for port, v in (hit[0] if isinstance(hit, tuple) else hit).items():
                    out[f"{n.id}:{port}"] = value_est(v)
                continue
        if not ins and n.spec.fixed_inputs():
            continue          # its inputs could not be estimated
        for port, e in ins:   # |▶ disk input: the input is copied to the cache folder first
            if port in n.disk_inputs and e.lazy:
                disk_need[disk_cache.root()] = disk_need.get(disk_cache.root(), 0) + e.bytes
        need, est = block_estimate(n, ins)
        for port in n.outputs():
            out[f"{n.id}:{port}"] = est
        if room is not None and need >= memory_guard.SMALL and need > room:
            problems.append(f"{n.title}: needs about {format_bytes(need)} of memory; "
                            f"{format_bytes(max(0, room))} can be used now")
    for where, need in disk_need.items():
        free = _free_disk(where)
        if free is not None and need > free - disk_cache.DISK_MARGIN:
            problems.append(f"{where}: about {format_bytes(need)} would be written there, "
                            f"{format_bytes(max(0, free - disk_cache.DISK_MARGIN))} is free")
    return problems
