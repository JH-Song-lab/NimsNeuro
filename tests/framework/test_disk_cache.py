"""RAM blocks with Keep on disk: the result is written to the cache folder and held as memory maps (same values),
its files go when the result is replaced / cleared / the block deleted, folders of dead processes are swept,
disk space is checked, and a large result held in memory while memory is short is reported."""
import os
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from nims.framework.core import load_plugins, memory_guard
from nims.framework.core.params import param
from nims.framework.core.registry import READERS, processor
from nims.framework.datatype import SignalData
from nims.framework.datatype.lazy import close_files
from nims.framework.graph import disk_cache, memory
from nims.framework.graph.cache import OutputCache
from nims.framework.graph.engine import Engine
from nims.framework.graph.model import DataNode, Graph, ProcessorNode, SinkNode
from nims.framework.io.writer_registry import write

load_plugins()


@dataclass
class _GainParams:
    k: float = param(2.0)


@processor("_Gain", inputs={"in": SignalData}, outputs={"out": SignalData}, params=_GainParams, category="_test",
           memory=lambda p, inputs: 0)
def _gain(p, **inputs):
    x = inputs["in"]
    return x.derive(np.asarray(x.data) * np.float32(p.k))


def signal(n_ch=4, n=20_000):
    rng = np.random.default_rng(1)
    return SignalData(data=rng.normal(size=(n_ch, n)).astype(np.float32), fs=1000.0, channels=[1, 2, 3, 4],
                      bad_intervals=[[1.0, 2.0]])


@contextmanager
def project():
    """A temporary project folder: its cache folder is where Keep on disk writes."""
    with tempfile.TemporaryDirectory() as tmp:
        disk_cache.set_workspace_source(lambda: os.path.join(tmp, "ws.nimsws"))
        try:
            yield tmp
        finally:
            disk_cache.set_workspace_source(lambda: None)
            close_files()
            disk_cache.remove_own()


def pipeline(tmp, x, disk=True):
    path = write(x, os.path.join(tmp, "rec.npz"))
    g = Graph()
    d = g.add_node(DataNode(path=path))
    a = g.add_node(ProcessorNode("_Gain", {"k": 3.0}))
    ram = g.add_node(SinkNode())
    ram.disk = disk
    g.connect(d, "out", a, "in")
    g.connect(a, "out", ram, "in")
    return g, a, ram


def test_result_kept_on_disk_has_the_same_values_and_its_files_go_with_it():
    x = signal()
    with project() as tmp:
        g, a, ram = pipeline(tmp, x)
        Engine(log=lambda *_: None, cache=OutputCache()).run(g)
        assert isinstance(ram.result.data, np.memmap)
        np.testing.assert_array_equal(ram.result.data, x.data * np.float32(3.0))
        assert ram.result.bad_intervals == [[1.0, 2.0]] and ram.result.channels == [1, 2, 3, 4]
        first = ram.disk_dir
        assert first.startswith(os.path.join(tmp, "cache")) and os.path.isdir(first)
        s = memory.summary(g)
        assert s["disk"] >= x.data.nbytes and s["results"] == 0     # on disk, not in memory
        a.params = _GainParams(k=5.0)                                # result replaced: old files go
        a.changed()
        Engine(log=lambda *_: None, cache=OutputCache()).run(g)
        np.testing.assert_array_equal(ram.result.data, x.data * np.float32(5.0))
        assert ram.disk_dir != first and not os.path.exists(first)
        second = ram.disk_dir
        memory.clear_held(g, [ram])                                  # Clear (memory panel / context menu)
        assert ram.result is None and not os.path.exists(second)
        Engine(log=lambda *_: None, cache=OutputCache()).run(g)
        third = ram.disk_dir
        ram.deleted()                                                # the block is deleted
        assert not os.path.exists(third)


def test_turning_keep_on_disk_on_moves_the_held_result():
    x = signal()
    with project() as tmp:
        g, _, ram = pipeline(tmp, x, disk=False)
        Engine(log=lambda *_: None).run(g)
        assert not isinstance(ram.result.data, np.memmap)
        ram.set_disk(True)
        assert isinstance(ram.result.data, np.memmap) and os.path.isdir(ram.disk_dir)
        np.testing.assert_array_equal(ram.result.data, x.data * np.float32(3.0))
        ram.deleted()


def test_a_recording_still_in_its_file_is_copied_in_pieces():
    from tests.helpers.in_file import in_file
    x = signal()
    with project() as tmp, in_file(x, piece_bytes=4 * 4 * 3000) as y:
        folder = disk_cache.new_folder("blk")
        kept = disk_cache.write(y, folder)
        np.testing.assert_array_equal(kept.data, x.data)
        del kept
        assert disk_cache.remove(folder)
        assert os.path.isdir(tmp)


def test_folders_of_closed_apps_are_swept_and_disk_space_is_checked():
    with tempfile.TemporaryDirectory() as base:
        dead = os.path.join(base, "999999991", "blk", "1")
        mine = os.path.join(base, str(os.getpid()), "blk", "1")
        for p in (dead, mine):
            os.makedirs(p)
        disk_cache.sweep(base)
        assert not os.path.exists(os.path.dirname(os.path.dirname(dead))) and os.path.isdir(mine)
        before = disk_cache.DISK_MARGIN
        disk_cache.DISK_MARGIN = 10 ** 18                            # "the disk is full"
        try:
            disk_cache.write(signal(), mine)
            raise AssertionError("expected NotEnoughDisk")
        except disk_cache.NotEnoughDisk as e:
            assert "free" in str(e)
        finally:
            disk_cache.DISK_MARGIN = before
    assert "OneDrive" in disk_cache.location_warning(r"C:\Users\me\OneDrive\project\cache")


def test_large_result_in_memory_while_memory_is_short_is_reported():
    events = []
    with project() as tmp:
        g, _, ram = pipeline(tmp, signal(), disk=False)
        g.listeners.append(lambda event, **kw: events.append((event, kw.get("node"))))
        small = memory_guard.SMALL
        memory_guard.SMALL = 1
        try:
            with memory_guard.pretend(free=memory_guard.RESERVE_MIN - 1):
                Engine(log=lambda *_: None).run(g)
        finally:
            memory_guard.SMALL = small
    assert ("ram_too_big", ram) in events
