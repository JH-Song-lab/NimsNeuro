"""The check before a Run: a block that would not fit in memory, or results that would not fit on disk, stop the
Run before it starts (every such block named); blocks that work in pieces on a signal still in its file pass;
blocks whose result is in the cache are not counted."""
import os
import tempfile
from contextlib import contextmanager

import numpy as np

from nims.framework.core import load_plugins, memory_guard
from nims.framework.core.memory_guard import GB
from nims.framework.core.registry import processor
from nims.framework.datatype import SignalData
from nims.framework.graph import disk_cache
from nims.framework.graph.cache import OutputCache
from nims.framework.graph.engine import Engine
from nims.framework.graph.model import DataNode, Graph, ProcessorNode, SinkNode
from nims.framework.graph.run_check import check_run
from nims.modlib.internal import filter_stream

load_plugins()
MB = 1024 ** 2


@processor("_NeedsTenGB", inputs={"in": SignalData}, outputs={"out": SignalData}, category="_test",
           memory=lambda p, ins: 10 * GB)
def _needs_ten_gb(p, **inputs):
    return inputs["in"]


@contextmanager
def recording(n_ch=8, n=200_000):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "rec.npz")
        SignalData(data=np.zeros((n_ch, n), np.float32), fs=1000.0, channels=list(range(1, n_ch + 1))).save(path)
        yield tmp, path


def chain(path, *blocks, save=None):
    g = Graph()
    prev = g.add_node(DataNode(path=path))
    port = "out"
    nodes = []
    for name in blocks:
        n = g.add_node(ProcessorNode(name))
        g.connect(prev, port, n, "in")
        prev, port = n, "out"
        nodes.append(n)
    sink = g.add_node(SinkNode("save", path=save) if save else SinkNode())
    g.connect(prev, port, sink, "in")
    return g, nodes


def test_a_block_that_would_not_fit_stops_the_run_before_it_starts():
    with recording() as (_tmp, path), memory_guard.pretend(free=4 * GB, total=8 * GB, cached=0):
        g, _ = chain(path, "Frequency filter", "_NeedsTenGB")
        problems = check_run(g)
        assert len(problems) == 1 and problems[0].startswith("_NeedsTenGB: needs about 10.0 GB")


def test_blocks_working_in_pieces_on_a_signal_in_its_file_pass_and_a_whole_block_does_not():
    small, read = memory_guard.SMALL, filter_stream.READ_BYTES
    memory_guard.SMALL, filter_stream.READ_BYTES = 1, 1024
    try:
        with recording() as (_tmp, path), memory_guard.pretend(free=memory_guard.RESERVE_MIN + 4 * MB, total=8 * GB,
                                                                     cached=0):
            # the 6.4 MB recording is more than half of the 4 MB that may be used: it stays in its file
            g, _ = chain(path, "Re-reference", "Frequency filter")
            assert check_run(g) == []
            g, _ = chain(path, "Re-reference", "Line noise removal")
            problems = check_run(g)
            assert [p.split(":")[0] for p in problems] == ["Line noise removal"]
    finally:
        memory_guard.SMALL, filter_stream.READ_BYTES = small, read


def test_blocks_with_a_cached_result_are_not_counted_and_disk_space_is_checked():
    with recording() as (tmp, path):
        cache = OutputCache()
        g, (big,) = chain(path, "_NeedsTenGB")
        with memory_guard.pretend(free=40 * GB, total=64 * GB):
            assert not Engine(log=lambda *_: None, cache=cache).run(g)
        g.nodes[next(k for k, n in g.nodes.items() if isinstance(n, SinkNode))].clear()
        with memory_guard.pretend(free=4 * GB, total=8 * GB, cached=0):
            assert check_run(g, cache=cache) == []           # its result is in the cache: it does not run
            assert check_run(g) != []
        before = disk_cache.DISK_MARGIN
        disk_cache.DISK_MARGIN = 10 ** 18                     # "the disk is full"
        try:
            g, _ = chain(path, "Re-reference", save=os.path.join(tmp, "out.npz"))
            problems = check_run(g)
            assert len(problems) == 1 and "would be written there" in problems[0]
        finally:
            disk_cache.DISK_MARGIN = before
