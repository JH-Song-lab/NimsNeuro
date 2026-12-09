"""Recordings bigger than memory: samples left in the file (FileArray), the memory check before a step, the
engine reading files for blocks that take arrays, and results too big for the result cache."""
import json
import os
import pickle
import tempfile
from contextlib import contextmanager

import numpy as np

from nims.framework.core import load_plugins, memory_guard
from nims.framework.core.memory_guard import GB, NotEnoughMemory
from nims.framework.core.registry import PROCESSORS, READERS, processor
from nims.framework.datatype import SignalData
from nims.framework.datatype.lazy import FileArray, close_files, has_lazy
from nims.framework.graph.cache import OutputCache
from nims.framework.graph.engine import Engine
from nims.framework.graph.model import ERROR, DataNode, Graph, ProcessorNode, SinkNode
from nims.framework.io.writer_registry import write

load_plugins()
SEEN = {}


@processor("_TakesArrays", inputs={"in": SignalData}, outputs={"out": SignalData}, category="_test")
def _takes_arrays(p, **inputs):
    SEEN.setdefault("arrays", []).append(inputs["in"].data)
    return inputs["in"]


@processor("_TakesArraysToo", inputs={"in": SignalData}, outputs={"out": SignalData}, category="_test")
def _takes_arrays_too(p, **inputs):
    SEEN.setdefault("arrays", []).append(inputs["in"].data)
    return inputs["in"]


@processor("_TakesFiles", inputs={"in": SignalData}, outputs={"out": SignalData}, category="_test", lazy=True,
           memory=lambda p, ins: 0)
def _takes_files(p, **inputs):
    SEEN.setdefault("files", []).append(inputs["in"].data)
    return inputs["in"]


@processor("_Huge", inputs={"in": SignalData}, outputs={"out": SignalData}, category="_test",
           memory=lambda p, ins: 10 * GB)
def _huge(p, **inputs):
    SEEN["huge ran"] = True
    return inputs["in"]


def signal(n_ch=5, n=30_000, seed=0) -> SignalData:
    rng = np.random.default_rng(seed)
    return SignalData(data=(rng.normal(size=(n_ch, n)) * 50).astype(np.float32), fs=1000.0,
                      channels=list(range(1, n_ch + 1)))


@contextmanager
def files():
    """An NWB file and a raw int16 .dat with gain/offset, written from known samples."""
    with tempfile.TemporaryDirectory() as tmp:
        x = signal()
        nwb = write(x, os.path.join(tmp, "rec.nwb"))
        raw = (np.arange(5 * 30_000, dtype=np.int64) % 2001 - 1000).astype(np.int16).reshape(30_000, 5)
        dat = os.path.join(tmp, "rec.dat")
        raw.tofile(dat)
        with open(os.path.join(tmp, "rec.json"), "w") as fh:
            json.dump({"sampling_frequency": 1000.0, "num_channels": 5, "dtype": "int16",
                       "gain_to_uV": 0.195, "offset_to_uV": -3.0}, fh)
        try:
            yield {"NWB": nwb, "Binary .dat": dat}
        finally:
            close_files()


def left_in_file():
    """Act as if memory were short: every recording stays in its file (small reads are still allowed)."""
    return memory_guard.pretend(free=0)


def test_reading_parts_gives_the_samples_of_reading_all():
    with files() as paths:
        for reader, path in paths.items():
            read = READERS[reader].func
            full = read(path).data
            assert isinstance(full, np.ndarray)            # small: read at once, as before
            with left_in_file():
                lazy = read(path).data
            assert isinstance(lazy, FileArray) and lazy.shape == full.shape and lazy.nbytes == full.nbytes
            for key in [(slice(1, 4), slice(100, 2000)), 3, (slice(None), slice(None, None, 700)),
                        ([4, 0], slice(-50, None)), (slice(None), -1), (2, slice(None, None, -9)), Ellipsis]:
                np.testing.assert_array_equal(lazy[key], full[key], err_msg=f"{reader} {key}")
            part = lazy.view(rows=[3, 1], start=5000, stop=12_000)
            np.testing.assert_array_equal(np.asarray(part), full[[3, 1], 5000:12_000])
            np.testing.assert_array_equal(part.view(rows=[1], start=10)[0, :5], full[1, 5010:5015])
            again = pickle.loads(pickle.dumps(part))       # what a worker process gets
            np.testing.assert_array_equal(again[0, -3:], full[3, 11_997:12_000])
            np.testing.assert_allclose(float((part * 2).sum()), float(full[[3, 1], 5000:12_000].sum() * 2),
                                       rtol=1e-5)


def test_dat_samples_are_scaled_to_microvolts():
    with files() as paths:
        x = READERS["Binary .dat"].func(paths["Binary .dat"])
        raw = (np.arange(5 * 30_000) % 2001 - 1000).reshape(30_000, 5).T
        np.testing.assert_allclose(x.data, raw * np.float32(0.195) - 3.0, rtol=1e-6, atol=1e-4)


def graph(path, *blocks):
    g = Graph()
    d = g.add_node(DataNode(path=path))
    nodes = []
    for name in blocks:
        n = g.add_node(ProcessorNode(name))
        g.connect(d, "out", n, "in")
        ram = g.add_node(SinkNode())
        g.connect(n, "out", ram, "in")
        nodes.append(n)
    return g, nodes


def test_blocks_get_arrays_unless_they_take_files():
    SEEN.clear()
    with files() as paths, left_in_file():
        g, _ = graph(paths["NWB"], "_TakesArrays", "_TakesArraysToo", "_TakesFiles")
        assert not Engine(log=lambda *_: None, cache=OutputCache()).run(g)
    a, b = SEEN["arrays"]
    assert isinstance(a, np.ndarray) and a is b                  # read once for both blocks
    assert isinstance(SEEN["files"][0], FileArray)


def test_a_step_that_does_not_fit_is_not_run():
    SEEN.clear()
    with files() as paths, memory_guard.pretend(free=4 * GB, total=8 * GB):
        g, (huge,) = graph(paths["NWB"], "_Huge")
        errors = Engine(log=lambda *_: None).run(g)
    assert errors and huge.state == ERROR and "huge ran" not in SEEN
    assert "needs about 10.0 GB" in huge.error and "Channel editor" in huge.error


def test_cached_results_make_room_before_a_step_is_refused():
    cache = OutputCache(budget_bytes=4 * GB)
    cache.put("old", np.ones(200 * 1024 ** 2 // 8))           # 200 MB of earlier results
    room = 100 * 1024 ** 2
    with memory_guard.pretend(free=memory_guard.RESERVE_MIN + room, total=8 * GB):
        memory_guard.require(250 * 1024 ** 2, "test")          # fits only with the cache emptied
        assert len(cache) == 0
        try:
            memory_guard.require(1 * GB, "test")
            raise AssertionError("expected NotEnoughMemory")
        except NotEnoughMemory as e:
            assert "needs about 1.0 GB" in str(e)


def test_result_bigger_than_the_cache_is_marked():
    with files() as paths:
        g, (n,) = graph(paths["NWB"], "_TakesArrays")
        Engine(log=lambda *_: None, cache=OutputCache(budget_bytes=1024)).run(g)
    assert any("bigger than the result cache" in w for w in n.warnings)


def test_saving_a_recording_left_in_its_file():
    with files() as paths, tempfile.TemporaryDirectory() as tmp:
        full = READERS["NWB"].func(paths["NWB"])
        with left_in_file():
            lazy = READERS["NWB"].func(paths["NWB"])
        assert has_lazy(lazy)
        out = write(lazy, os.path.join(tmp, "copy.npz"))
        np.testing.assert_array_equal(SignalData.load(out).data, full.data)


# --- blocks that work piece by piece (stream="chunk"): ComputedArray ---------------------------------------
CALLS = []


def _times(source, rows, a, b, k):
    """Test compute function: k × the source (records the pieces it is asked for)."""
    CALLS.append((a, b))
    return source.read(rows, a, b) * np.float32(k)


@processor("_TimesK", inputs={"in": SignalData}, outputs={"out": SignalData}, category="_test", stream="chunk",
           memory=lambda p, ins: 0)
def _times_k(p, **inputs):
    from nims.framework.datatype.lazy import ComputedArray, LazyArray
    x = inputs["in"]
    if isinstance(x.data, LazyArray):
        return x.derive(ComputedArray(x.data, _times, x.data.shape, {"k": 3.0}, chunk=1000, name="_TimesK"))
    return x.derive(np.asarray(x.data) * np.float32(3.0))


def test_a_chunk_block_computes_only_the_parts_that_are_read():
    from nims.framework.datatype.lazy import ComputedArray
    assert PROCESSORS["_TimesK"].lazy and PROCESSORS["_TimesK"].stream == "chunk"
    with files() as paths, tempfile.TemporaryDirectory() as tmp:
        full = READERS["NWB"].func(paths["NWB"]).data * np.float32(3.0)
        g, (blk,) = graph(paths["NWB"], "_TimesK")
        ram = next(n for n in g.nodes.values() if isinstance(n, SinkNode))
        with left_in_file():
            assert not Engine(log=lambda *_: None).run(g)
        y = ram.result.data
        assert isinstance(y, ComputedArray)
        from nims.framework.datatype import lazy
        before, lazy.BLOCK_BYTES = lazy.BLOCK_BYTES, 5 * 4 * 2500   # pieces of ~2500 samples ...
        try:
            CALLS.clear()
            np.testing.assert_array_equal(y[2, 1500:4600], full[2, 1500:4600])
            assert CALLS == [(1500, 2000), (2000, 4000), (4000, 4600)]   # ... cut on multiples of the step (1000)
        finally:
            lazy.BLOCK_BYTES = before
        np.testing.assert_array_equal(np.asarray(y.view(rows=[4, 0], start=100)), full[[4, 0], 100:])
        np.testing.assert_array_equal(pickle.loads(pickle.dumps(y))[1, -5:], full[1, -5:])
        out = write(ram.result, os.path.join(tmp, "out.npz"))           # Save: read (computed) first
        np.testing.assert_array_equal(SignalData.load(out).data, full)


def test_a_filter_on_a_recording_left_in_its_file_counts_its_states():
    """The result cache counts what a piece-by-piece result holds itself (the filter's states), not 0."""
    from nims.framework.core.params import from_dict
    from nims.framework.datatype.lazy import ComputedArray
    from nims.framework.graph.cache import estimate_bytes
    with files() as paths:
        with left_in_file():
            x = READERS["NWB"].func(paths["NWB"])
        spec = PROCESSORS["Frequency filter"]
        y = spec.run(from_dict(spec.params_cls, {}), {"in": x})["out"]
        assert isinstance(y.data, ComputedArray)
        held = estimate_bytes(y.data.params)
        assert held > 0 and estimate_bytes(y) == held and estimate_bytes(x) == 0
        # a block after it keeps it (its states) in memory: counted with it too
        ref = PROCESSORS["Re-reference"]
        z = ref.run(from_dict(ref.params_cls, {}), {"in": y})["out"]
        assert isinstance(z.data, ComputedArray) and estimate_bytes(z) >= held
