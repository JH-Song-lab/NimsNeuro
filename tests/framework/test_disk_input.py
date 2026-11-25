"""|▶ disk input: a block that goes over its input more than once reads a computed input (ComputedArray) from a
copy on disk — the blocks before it compute it once, the result is the same, the copy is reused while the input
stays the same and goes when it changes / the option is off / the block is deleted; saved with the workspace."""
import os
import tempfile

import numpy as np

from nims.framework.core import load_plugins, memory_guard
from nims.framework.datatype import SignalData
from nims.framework.datatype.lazy import close_files
from nims.framework.graph import disk_cache
from nims.framework.graph.cache import OutputCache
from nims.framework.graph.engine import Engine
from nims.framework.graph.model import DataNode, Graph, ProcessorNode, SinkNode
from nims.framework.graph.nodes.processor_node import ProcessorNode as PN
from nims.framework.io.writer_registry import write
from nims.modlib.internal import filter_stream
from nims.modules.processor.filter import rereference

load_plugins()
CALLS = []


def build(tmp):
    rng = np.random.default_rng(4)
    x = SignalData(data=(rng.normal(size=(4, 40_000)) * 30).astype(np.float32), fs=20000.0, channels=[1, 2, 3, 4])
    path = write(x, os.path.join(tmp, "rec.dat"), dtype="float32")   # a format read part by part
    g = Graph()
    d = g.add_node(DataNode(path=path))
    car = g.add_node(ProcessorNode("Re-reference"))
    flt = g.add_node(ProcessorNode("Frequency filter"))
    ram = g.add_node(SinkNode())
    g.connect(d, "out", car, "in")
    g.connect(car, "out", flt, "in")
    g.connect(flt, "out", ram, "in")
    return g, car, flt, ram


def counting(original):
    def part(*a, **k):
        CALLS.append(1)
        return original(*a, **k)
    return part


def test_disk_input_computes_the_input_once_and_gives_the_same_result():
    step, part, read = filter_stream.STEP, rereference.reference_part, filter_stream.READ_BYTES
    filter_stream.STEP, filter_stream.READ_BYTES = 4096, 1024   # small pieces; nothing above the memory check
    rereference.reference_part = counting(part)
    try:
        with tempfile.TemporaryDirectory() as tmp, memory_guard.pretend(free=0):
            disk_cache.set_workspace_source(lambda: os.path.join(tmp, "ws.nimsws"))
            g, car, flt, ram = build(tmp)
            assert flt.disk_input_ports() == ["in"] and car.disk_input_ports() == []
            CALLS.clear()
            assert not Engine(log=lambda *_: None).run(g)
            without = np.asarray(ram.result.data)
            passes_without = len(CALLS)
            flt.set_disk_input("in", True)
            ram.clear()                                          # run the blocks again
            CALLS.clear()
            cache = OutputCache()
            assert not Engine(log=lambda *_: None, cache=cache).run(g)
            folder = flt._disk_copies["in"][1]
            assert os.path.exists(os.path.join(folder, "data.npy"))
            passes_with = len(CALLS)
            np.testing.assert_array_equal(np.asarray(ram.result.data), without)
            assert passes_with < passes_without                  # the re-reference was computed once
            flt.params.low = 250.0                               # the block changes, its input does not
            flt.changed()
            assert not Engine(log=lambda *_: None, cache=cache).run(g)
            assert flt._disk_copies["in"][1] == folder           # the same copy is read again
            d = flt.to_dict()
            assert d["disk_inputs"] == ["in"] and PN.from_dict(d).disk_inputs == {"in"}
            car.params.method = "CMR (median)"                   # the input changes: a new copy
            car.changed()
            assert not Engine(log=lambda *_: None, cache=cache).run(g)
            assert flt._disk_copies["in"][1] != folder and not os.path.exists(folder)
            second = flt._disk_copies["in"][1]
            ram.clear()
            flt.set_disk_input("in", False)                      # off: the copy goes
            assert not os.path.exists(second)
            flt.set_disk_input("in", True)
            assert not Engine(log=lambda *_: None, cache=cache).run(g)
            third = flt._disk_copies["in"][1]
            ram.clear()
            flt.deleted()                                        # deleted: the copy goes
            assert not os.path.exists(third)
            del g, car, flt, ram
            close_files()                                        # the recording, before its folder goes
            import gc
            gc.collect()
    finally:
        filter_stream.STEP, rereference.reference_part, filter_stream.READ_BYTES = step, part, read
        disk_cache.set_workspace_source(lambda: None)
        close_files()
