"""Engine: lazy data blocks, the result cache (only what changed is computed again), RAM / Save checkpoints,
memory release, variadic / optional / parameter-dependent ports, annotations, warnings, Live session."""
import dataclasses
import os
import tempfile
from dataclasses import dataclass

import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core.params import param
from nims.framework.core.registry import PROCESSORS, processor, viewer
from nims.framework.datatype import SignalData
from nims.framework.datatype.annotations import annotate, good_mask, good_rows, good_segments, in_bad_intervals, merge_intervals
from nims.framework.graph.cache import OutputCache
from nims.framework.graph.engine import Engine
from nims.framework.graph.live import LiveSession, Subscription, affects
from nims.framework.graph.model import DONE, STALE, DataNode, Graph, ProcessorNode, SinkNode
from nims.framework.graph.serialize import Workspace

load_plugins()
FS = 1000.0


def sig(n_ch=4, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    return SignalData(data=rng.normal(size=(n_ch, n)).astype(np.float32), fs=FS, channels=list(range(1, n_ch + 1)))


# --- test-only blocks ---------------------------------------------------------
CALLS = []


@dataclass
class ScaleParams:
    k: float = param(2.0)


@processor("_Scale", inputs={"in": SignalData}, outputs={"out": SignalData}, params=ScaleParams, category="_test")
def _scale(p, **inputs):
    CALLS.append(("scale", p.k))
    x = inputs["in"]
    return x.derive(x.data * p.k)


@processor("_Concat", inputs={"in*": SignalData}, outputs={"out": SignalData}, category="_test")
def _concat(p, **inputs):
    xs = inputs["in"]
    CALLS.append(("concat", len(xs)))
    return xs[0].derive(np.concatenate([x.data for x in xs], axis=1))


@dataclass
class SplitParams:
    parts: int = param(2)


@processor("_Split", inputs={"in": SignalData}, params=SplitParams, category="_test",
           outputs_fn=lambda p: {f"out{i + 1}": SignalData for i in range(p.parts)})
def _split(p, **inputs):
    x = inputs["in"]
    rows = np.array_split(np.arange(x.n_channels), p.parts)
    return {f"out{i + 1}": x.derive(x.data[r], channels=[x.channels[j] for j in r]) for i, r in enumerate(rows)}


@viewer("_Peek", inputs={"in": SignalData}, outputs={"out": SignalData}, params=ScaleParams, category="_test")
def _peek(p, **inputs):
    return inputs["in"]


# --- tests ----------------------------------------------------------------------
def test_lazy_data_block_probes_without_loading():
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "raw.npz")
        sig().save(p)
        g = Graph()
        d = g.add_node(DataNode(path=p))
        s = d.probe()
        assert d.data is None and d.kind == "signal"
        assert s["channels"] == 4 and s["fs"] == "1000 Hz" and "5.000 s" in s["length"]
        assert d.outputs()["out"] is SignalData  # type known from metadata → type-checked links
        ram = g.add_node(SinkNode("ram"))
        g.connect(d, "out", ram, "in")
        assert d.data is None  # still not loaded until run
        Engine(log=lambda *_: None).run(g)
        assert d.data is not None and ram.state == DONE


def test_fingerprint_cache_recomputes_only_downstream():
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "raw.npz")
        sig().save(p)
        g = Graph()
        d = g.add_node(DataNode(path=p))
        a = g.add_node(ProcessorNode("_Scale", {"k": 2}))
        b = g.add_node(ProcessorNode("_Scale", {"k": 3}))
        ram = g.add_node(SinkNode("ram"))
        g.connect(d, "out", a, "in")
        g.connect(a, "out", b, "in")
        g.connect(b, "out", ram, "in")
        eng = Engine(log=lambda *_: None, cache=OutputCache())
        CALLS.clear()
        eng.run(g)
        assert CALLS == [("scale", 2.0), ("scale", 3.0)]
        CALLS.clear()
        b.set_params(ScaleParams(k=5))
        assert ram.state == STALE
        eng.run(g)
        assert CALLS == [("scale", 5.0)]  # 'a' came from the cache
        first = ram.result.data.copy()
        CALLS.clear()
        b.set_params(ScaleParams(k=3))  # back to an earlier value → cache hit, nothing runs
        eng.run(g)
        assert CALLS == [] and not np.allclose(first, ram.result.data)


def test_save_block_reused_after_reopen_when_pipeline_unchanged():
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "raw.npz")
        sig().save(p)
        g = Graph()
        d = g.add_node(DataNode(path=p))
        a = g.add_node(ProcessorNode("_Scale"))
        sv = g.add_node(SinkNode("save", path=os.path.join(tmp, "a.npz")))
        g.connect(d, "out", a, "in")
        g.connect(a, "out", sv, "in")
        Engine(log=lambda *_: None).run(g)
        ws = Workspace(g, os.path.join(tmp, "w.nimsws"))
        ws.save()
        g2 = Workspace.load(ws.path).graph
        sv2 = g2.nodes[sv.id]
        sv2.state = STALE  # even if marked stale, the unchanged fingerprint proves the file is current
        CALLS.clear()
        Engine(log=lambda *_: None).run(g2)
        assert CALLS == [] and sv2.state == DONE


def _chain(tmp):
    """raw -> a -> RAM -> b -> Save"""
    p = os.path.join(tmp, "raw.npz")
    sig().save(p)
    g = Graph()
    d = g.add_node(DataNode(path=p))
    a = g.add_node(ProcessorNode("_Scale", {"k": 2}))
    ram = g.add_node(SinkNode("ram"))
    b = g.add_node(ProcessorNode("_Scale", {"k": 3}))
    sv = g.add_node(SinkNode("save", path=os.path.join(tmp, "out.npz")))
    for src, dst in ((d, a), (a, ram), (ram, b), (b, sv)):
        g.connect(src, "out", dst, "in")
    return g, d, a, ram, b, sv


def test_ram_block_is_a_checkpoint():
    with tempfile.TemporaryDirectory() as tmp:
        g, d, a, ram, b, sv = _chain(tmp)
        eng = Engine(log=lambda *_: None, cache=OutputCache())
        assert eng.run(g) == []
        d.unload()
        eng.cache.clear()
        CALLS.clear()
        b.set_params(ScaleParams(k=5))  # below the RAM block: starts from it
        assert eng.run(g) == [] and CALLS == [("scale", 5.0)] and d.data is None
        a.set_params(ScaleParams(k=7))  # above it: the blocks below still start from what it holds
        assert ram.state == STALE
        CALLS.clear()
        assert eng.run(g, [sv]) == [] and CALLS == [] and d.data is None
        assert np.allclose(sv.result.data, ram.result.data * 5)
        CALLS.clear()
        assert eng.run(g, [sv, ram]) == []  # running the RAM block refreshes it first, then the Save
        assert CALLS == [("scale", 7.0), ("scale", 5.0)] and ram.state == sv.state == DONE
        assert np.allclose(sv.result.data, d.data.data * 35, atol=1e-4)


def test_blocks_without_input_pass_on_what_they_hold():
    with tempfile.TemporaryDirectory() as tmp:
        g, d, a, ram, b, sv = _chain(tmp)
        Engine(log=lambda *_: None).run(g)
        expected = sv.result.data.copy()
        c = g.add_node(ProcessorNode("_Scale", {"k": 10}))
        out = g.add_node(SinkNode("ram"))
        g.connect(sv, "out", c, "in")
        g.connect(c, "out", out, "in")
        g.disconnect(g.input_link(sv, "in"))
        g.disconnect(g.input_link(ram, "in"))
        ws = Workspace(g, os.path.join(tmp, "w.nimsws"))
        ws.save()
        g2 = Workspace.load(ws.path).graph
        sv2, ram2, out2 = g2.nodes[sv.id], g2.nodes[ram.id], g2.nodes[out.id]
        assert sv2.outputs()["out"] is SignalData  # typed output with nothing connected
        CALLS.clear()
        errors = Engine(log=lambda *_: None).run(g2)
        assert CALLS == [("scale", 10.0)] and np.allclose(out2.result.data, expected * 10)
        assert sv2.state == DONE and g2.nodes[d.id].data is None
        assert len(errors) == 1 and errors[0].node is ram2 and "no result" in str(errors[0])  # RAM is not kept


def test_memory_before_finished_checkpoints_is_released():
    from nims.framework.graph import memory
    with tempfile.TemporaryDirectory() as tmp:
        g, d, a, ram, b, sv = _chain(tmp)
        cache = OutputCache()
        eng = Engine(log=lambda *_: None, cache=cache)
        side = g.add_node(ProcessorNode("_Scale", {"k": 9}))  # fed by `a`, feeds nothing: a viewer's block
        g.connect(a, "out", side, "in")
        assert eng.run(g) == [] and d.data is not None and len(cache) == 2
        assert {n.id for n in memory.releasable(g)} == {b.id}  # `a` also feeds `side`, so `d` stays too
        g.remove_node(side)
        assert {n.id for n in memory.releasable(g)} == {d.id, a.id, b.id}
        freed = memory.release(g, cache, eng)
        assert freed["data"] == 1 and freed["results"] == 2 and freed["bytes"] > 0
        assert d.data is None and len(cache) == 0 and ram.result is not None and sv.result is not None
        CALLS.clear()
        b.set_params(ScaleParams(k=5))  # below the RAM block: runs from it, the file stays unloaded
        assert eng.run(g) == [] and CALLS == [("scale", 5.0)] and d.data is None
        a.set_params(ScaleParams(k=4))  # RAM block out of date: nothing above it is released
        assert memory.releasable(g) == []
        mem = g.add_node(DataNode())  # data without a file is never unloaded
        mem.data = sig()
        keep = g.add_node(SinkNode("ram"))
        g.connect(mem, "out", keep, "in")
        assert eng.run(g, [keep]) == [] and mem in memory.releasable(g)
        memory.release(g, cache, eng)
        assert mem.data is not None


def test_variadic_inputs_grow_and_keep_port_order():
    g = Graph()
    xs = [g.add_node(DataNode()) for _ in range(3)]
    for i, x in enumerate(xs):
        x.data = sig(n=100 * (i + 1), seed=i)
    c = g.add_node(ProcessorNode("_Concat"))
    assert list(c.inputs()) == ["in1"]
    g.connect(xs[0], "out", c, "in1")
    assert list(c.inputs()) == ["in1", "in2"]
    g.connect(xs[2], "out", c, "in2")
    g.connect(xs[1], "out", c, "in3")
    assert list(c.inputs()) == ["in1", "in2", "in3", "in4"]
    ram = g.add_node(SinkNode("ram"))
    g.connect(c, "out", ram, "in")
    assert Engine(log=lambda *_: None).run(g) == []
    assert ram.result.n_samples == 100 + 300 + 200  # in1, in2 (=xs[2]), in3 (=xs[1])


def test_param_dependent_outputs_prune_links():
    g = Graph()
    x = g.add_node(DataNode())
    x.data = sig()
    s = g.add_node(ProcessorNode("_Split", {"parts": 3}))
    assert list(s.outputs()) == ["out1", "out2", "out3"]
    rams = [g.add_node(SinkNode("ram")) for _ in range(3)]
    g.connect(x, "out", s, "in")
    for i, r in enumerate(rams):
        g.connect(s, f"out{i + 1}", r, "in")
    s.set_params(SplitParams(parts=2))
    assert list(s.outputs()) == ["out1", "out2"] and len(g.output_links(s)) == 2
    assert Engine(log=lambda *_: None).run(g, rams[:2]) == []
    assert rams[0].result.n_channels == 2 and rams[1].result.n_channels == 2


def test_annotations_helpers_and_propagation():
    x = sig(n_ch=3, n=1000)
    assert merge_intervals([[0.5, 0.6], [0.1, 0.2], [0.15, 0.3]]) == [[0.1, 0.3], [0.5, 0.6]]
    y = annotate(x, intervals=[[0.1, 0.2]], channels=[2])
    y = annotate(y, intervals=[[0.15, 0.3]])
    assert y.bad_intervals == [[0.1, 0.3]] and y.bad_channels == [2]
    assert good_rows(y) == [0, 2]
    m = good_mask(y)
    assert not m[100:300].any() and m[:100].all() and m[300:].all()
    assert good_segments(y) == [(0, 100), (300, 1000)]
    assert list(in_bad_intervals(y, [0.05, 0.2, 0.35])) == [False, True, False]
    # carried through processing blocks
    ff = PROCESSORS["Frequency filter"]
    z = ff.run(ff.params_cls(mode="High-pass", low=10.0), {"in": y})["out"]
    assert z.bad_intervals == y.bad_intervals and z.bad_channels == [2]
    te = PROCESSORS["Time editor"]
    cut = te.run(te.params_cls(ranges="0.2-end"), {"in": y})["out1"]
    assert cut.t0 == 0.2 and cut.bad_intervals == [[0.2, 0.3]]  # absolute time, clipped to the cut
    with tempfile.TemporaryDirectory() as tmp:
        y.save(os.path.join(tmp, "y.npz"))
        from nims.framework.datatype import DataObject
        assert DataObject.load(os.path.join(tmp, "y.npz")).bad_intervals == [[0.1, 0.3]]


def test_live_session_affects_and_preview_does_not_commit():
    g = Graph()
    x = g.add_node(DataNode())
    x.data = sig()
    a = g.add_node(ProcessorNode("_Scale"))
    v = g.add_node(ProcessorNode("_Peek"))
    other = g.add_node(ProcessorNode("_Scale"))
    ram = g.add_node(SinkNode("ram"))
    g.connect(x, "out", a, "in")
    g.connect(a, "out", v, "in")
    g.connect(x, "out", other, "in")
    g.connect(a, "out", ram, "in")
    assert v.has_window and not a.has_window and not v.is_view
    assert affects(a, v) and affects(x, v) and not affects(other, v)
    session = LiveSession(g, auto_fill=False)
    got = []
    sub = session.subscribe(Subscription(node=v, on_result=got.append))
    assert session.affected(a) == [sub] and session.affected(other) == []
    res = session.compute(sub)
    np.testing.assert_allclose(res["inputs"]["in"].data, x.data.data * 2)
    assert "out" in res["outputs"] and session.is_current(sub)
    a.set_params(dataclasses.replace(a.params, k=4))
    assert not session.is_current(sub)
    # preview on a RAM block does not store into it
    session.compute(session.subscribe(Subscription(node=ram, on_result=got.append)))
    assert ram.result is None


def test_window_below_a_ram_block_fills_it_and_frees_the_steps_before():
    with tempfile.TemporaryDirectory() as tmp:
        g, d, a, ram, b, sv = _chain(tmp)
        g.remove_node(sv)
        v = g.add_node(ProcessorNode("_Peek"))
        g.connect(b, "out", v, "in")
        session = LiveSession(g, OutputCache())
        said = []
        session.on_message = said.append
        sub = session.subscribe(Subscription(node=v, on_result=lambda r: None))
        CALLS.clear()
        res = session.compute(sub)  # opening the viewer fills the RAM block, then lets go of the raw data
        assert ram.state == DONE and ram.result is not None and d.data is None
        assert CALLS == [("scale", 2.0), ("scale", 3.0)] and said and "RAM" in said[0]
        np.testing.assert_allclose(res["inputs"]["in"].data, ram.result.data * 3)
        CALLS.clear()
        b.set_params(ScaleParams(k=5))  # below the RAM block: runs from it, the file stays unloaded
        session.compute(sub)
        assert CALLS == [("scale", 5.0)] and d.data is None
        a.set_params(ScaleParams(k=7))  # above it: the RAM block is filled again from the file
        assert ram.state == STALE
        CALLS.clear()
        res = session.compute(sub)
        assert CALLS == [("scale", 7.0), ("scale", 5.0)] and ram.state == DONE and d.data is None
        np.testing.assert_allclose(res["inputs"]["in"].data, sig().data * 35, rtol=1e-5)
        # a window on a block above the RAM block keeps what it pulls in memory
        up = session.subscribe(Subscription(node=a, on_result=lambda r: None))
        session.compute(up)
        a.set_params(ScaleParams(k=8))
        session.compute(sub)
        assert ram.state == DONE and d.data is not None
        # no auto fill while a Run is writing the blocks itself
        session.unsubscribe(up)
        a.set_params(ScaleParams(k=9))
        session.can_fill = lambda: False
        session.compute(sub)
        assert ram.state == STALE


@processor("_Warns", inputs={"in": SignalData}, outputs={"out": SignalData}, category="_test")
def _warns(p, **inputs):
    from nims.framework.core.warnings import warn
    warn("something odd")
    return inputs["in"]


def test_block_warnings_are_collected_and_survive_cache():
    g = Graph()
    x = g.add_node(DataNode())
    x.data = sig()
    wn = g.add_node(ProcessorNode("_Warns"))
    ram = g.add_node(SinkNode("ram"))
    g.connect(x, "out", wn, "in")
    g.connect(wn, "out", ram, "in")
    log = []
    eng = Engine(log=log.append, cache=OutputCache())
    eng.run(g)
    assert wn.warnings == ["something odd"] and any("[warning]" in m for m in log)
    wn.warnings = []
    ram.clear()
    eng.run(g)  # served from cache: warnings restored
    assert wn.warnings == ["something odd"]


@processor("_Opt", inputs={"in": SignalData, "extra?": SignalData}, outputs={"out": SignalData}, category="_test")
def _opt(p, **inputs):
    return inputs["in"] if inputs["extra"] is None else inputs["extra"]


def test_optional_inputs():
    g = Graph()
    x, y = g.add_node(DataNode()), g.add_node(DataNode())
    x.data, y.data = sig(seed=1), sig(seed=2)
    o = g.add_node(ProcessorNode("_Opt"))
    assert set(o.inputs()) == {"in", "extra"}
    ram = g.add_node(SinkNode("ram"))
    g.connect(x, "out", o, "in")
    g.connect(o, "out", ram, "in")
    assert Engine(log=lambda *_: None).run(g) == [] and ram.result is x.data
    g.connect(y, "out", o, "extra")
    assert Engine(log=lambda *_: None).run(g) == [] and ram.result is y.data


@dataclass
class ViewParams:
    k: float = param(2.0)
    color: str = param("red", view=True)
    ch: str = param("", view=lambda p: p.k > 0)


@processor("_ViewTest", inputs={"in": SignalData}, outputs={"out": SignalData}, params=ViewParams, category="_test")
def _view_test(p, **inputs):
    CALLS.append(("view", p.k))
    return inputs["in"]


def test_view_only_params_do_not_invalidate_or_recompute():
    g = Graph()
    x = g.add_node(DataNode())
    x.data = sig()
    v = g.add_node(ProcessorNode("_ViewTest"))
    ram = g.add_node(SinkNode("ram"))
    g.connect(x, "out", v, "in")
    g.connect(v, "out", ram, "in")
    eng = Engine(log=lambda *_: None, cache=OutputCache())
    eng.run(g)
    CALLS.clear()
    v.set_params(ViewParams(color="blue", ch="5"))       # display only (k > 0 → ch is view-only)
    assert ram.state == DONE
    eng.run(g)
    assert CALLS == []
    v.set_params(ViewParams(k=-1, color="blue", ch="5"))  # k changes → real change
    assert ram.state == STALE
    eng.run(g)
    CALLS.clear()
    v.set_params(ViewParams(k=-1, color="blue", ch="7"))  # k <= 0 → ch now affects results
    assert ram.state == STALE


def test_a_recording_changed_on_disk_is_read_again():
    """A data block that read its file before the file changed passes on the new samples (not the old ones under
    the new file's fingerprint), also through the result cache."""
    import time
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "rec.npz")
        SignalData(data=np.ones((2, 100), np.float32), fs=FS, channels=[1, 2]).save(path)
        g = Graph()
        d = g.add_node(DataNode(path=path))
        s = g.add_node(ProcessorNode("_Scale", params={"k": 2.0}))
        g.connect(d, "out", s, "in")
        eng = Engine(log=lambda m: None, cache=OutputCache(), commit=False)
        assert float(eng.evaluate(g, s, inputs=False)["outputs"]["out"].data[0, 0]) == 2.0
        time.sleep(0.02)
        SignalData(data=np.full((2, 100), 5, np.float32), fs=FS, channels=[1, 2]).save(path)
        assert d.file_changed()
        assert float(eng.evaluate(g, s, inputs=False)["outputs"]["out"].data[0, 0]) == 10.0
        assert not d.file_changed()
        d.unload()


def test_marks_give_the_same_samples_whatever_the_start_time():
    """A bad interval edge that falls on a sample (2.2 s at 5 kHz) gives the same clean samples on a recording that
    starts at 0 s and on one that starts at 100 s (102.2 - 100 is 2.200000000000003 in floating point)."""
    rng = np.random.default_rng(1)
    a = SignalData(data=rng.normal(size=(2, 20000)).astype(np.float32), fs=5000.0, channels=[1, 2])
    b = a.derive(a.data.copy())
    b.t0 = 100.0
    a.bad_intervals, b.bad_intervals = [[2.0, 2.2]], [[102.0, 102.2]]
    assert np.array_equal(good_mask(a), good_mask(b)) and (~good_mask(a)).sum() == 1000
    assert good_segments(a) == good_segments(b)
    times = np.arange(20000) / 5000.0
    assert np.array_equal(in_bad_intervals(a, times), in_bad_intervals(b, 100.0 + times))
    assert in_bad_intervals(b, 100.0 + times).sum() == 1000


def test_marks_on_a_day_long_clock_still_hit_the_right_samples():
    """in_bad_intervals at t0 = 86400 s (a day-long clock, 30 kHz) agrees with good_mask sample for sample."""
    a = SignalData(data=np.zeros((1, 60000), np.float32), fs=30000.0, channels=[1], t0=86400.0)
    a.bad_intervals = [[86400.5, 86400.6]]
    times = 86400.0 + np.arange(60000) / 30000.0
    assert np.array_equal(in_bad_intervals(a, times), ~good_mask(a))


def test_running_ram_and_save_blocks_again_after_the_recording_changed_on_disk():
    """A RAM / Save block that holds a result of the old file is refreshed when it is run (not passed on as done)."""
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = os.path.join(tmp, "rec.npz"), os.path.join(tmp, "saved.npz")
        SignalData(data=np.full((2, 100), 10.0, np.float32), fs=FS, channels=[1, 2]).save(src)
        g = Graph()
        d = g.add_node(DataNode(path=src))
        s = g.add_node(ProcessorNode("_Scale", params={"k": 2.0}))
        ram = g.add_node(SinkNode("ram"))
        save = g.add_node(SinkNode("save", path=dst))
        g.connect(d, "out", s, "in")
        g.connect(s, "out", ram, "in")
        g.connect(s, "out", save, "in")
        eng = Engine(log=lambda m: None)
        assert eng.run(g, [ram, save]) == [] and float(ram.result.data[0, 0]) == 20.0
        SignalData(data=np.full((2, 100), 50.0, np.float32), fs=FS, channels=[1, 2]).save(src)
        st = os.stat(src)
        os.utime(src, (st.st_atime + 2, st.st_mtime + 2))
        assert eng.run(g, [ram, save]) == []
        assert float(ram.result.data[0, 0]) == 100.0 and float(SignalData.load(dst).data[0, 0]) == 100.0
        d.unload()
