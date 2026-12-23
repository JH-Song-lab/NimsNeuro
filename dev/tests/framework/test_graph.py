"""Headless tests of the framework: data, processors, engine, workspace, templates, packages.

Run with `python -m pytest tests` (or `python tests/run_tests.py` without pytest).
"""
import os
import tempfile

import numpy as np
from scipy import signal

from nims.framework.core import load_plugins
from nims.framework.core.registry import processor
from nims.framework.datatype import DataObject, EpochedData, SignalData
from nims.framework.graph import grouping
from nims.framework.graph.engine import Engine
from nims.framework.graph.model import (DONE, ERROR, MISSING, STALE, DataNode, Graph, GraphError, ProcessorNode,
                              SinkNode)
from nims.framework.graph.package import pack, unpack
from nims.framework.graph.serialize import Workspace
from nims.framework.graph.template import load_template, save_template

load_plugins()

FS = 20000.0


def make_signal(n_ch=4, seconds=1.0, seed=0) -> SignalData:
    rng = np.random.default_rng(seed)
    n = int(FS * seconds)
    t = np.arange(n) / FS
    data = (rng.normal(size=(n_ch, n)) + np.sin(2 * np.pi * 60 * t)).astype(np.float32)
    return SignalData(data=data, fs=FS, channels=list(range(1, n_ch + 1)),
                      source={"format": "synthetic", "name": "sig", "path": ""})


def write_signal(d: str, name="raw.npz", **kw) -> str:
    p = os.path.join(d, name)
    make_signal(**kw).save(p)
    return p


def pipeline(tmp: str):
    """raw -> Time editor -> Frequency filter -> RAM, and Frequency filter -> Save."""
    g = Graph()
    raw = g.add_node(DataNode(path=write_signal(tmp), pos=(0, 0)))
    sel = g.add_node(ProcessorNode("Time editor", {"ranges": "0.1-0.6"}, pos=(200, 0)))
    bp = g.add_node(ProcessorNode("Frequency filter", {"low": 300, "high": 3000, "order": 4}, pos=(400, 0)))
    ram = g.add_node(SinkNode("ram", pos=(600, 0)))
    save = g.add_node(SinkNode("save", path=os.path.join(tmp, "out", "bp.npz"), pos=(600, 100)))
    g.connect(raw, "out", sel, "in")
    g.connect(sel, "out1", bp, "in")
    g.connect(bp, "out", ram, "in")
    g.connect(bp, "out", save, "in")
    return g, dict(raw=raw, sel=sel, bp=bp, ram=ram, save=save)


# ---------------------------------------------------------------------------
def test_data_roundtrip_and_summary():
    with tempfile.TemporaryDirectory() as tmp:
        x = make_signal()
        p = os.path.join(tmp, "x.npz")
        x.save(p)
        y = DataObject.load(p)
        assert isinstance(y, SignalData)
        np.testing.assert_array_equal(x.data, y.data)
        s = y.summary()
        assert s["channels"] == 4 and s["type"] == "Continuous" and "fs" in s and "length" in s
        assert "header" not in s  # brief view stays brief


def test_reader_lookup():
    from nims.framework.core.registry import find_reader
    assert find_reader("a.rhs").name == "Intan RHS"
    assert find_reader("a.ns5").name == "Blackrock NSx"
    assert find_reader("a.TSQ").folder
    assert find_reader("a.xyz") is None


def test_chain_matches_direct_scipy():
    with tempfile.TemporaryDirectory() as tmp:
        g, n = pipeline(tmp)
        errors = Engine(log=lambda *_: None).run(g)
        assert errors == []
        out = n["ram"].result
        raw = DataObject.load(n["raw"].path)
        a, b = int(0.1 * FS), int(0.6 * FS)
        sos = signal.butter(4, [300, 3000], btype="bandpass", fs=FS, output="sos")
        expected = signal.sosfiltfilt(sos, raw.data[:, a:b], axis=-1)
        np.testing.assert_allclose(out.data, expected, rtol=1e-4, atol=1e-4)
        assert out.channels == [1, 2, 3, 4] and abs(out.t0 - 0.1) < 1e-12
        assert [h["op"] for h in out.history] == ["Time editor", "Frequency filter"]
        assert n["save"].state == DONE and os.path.exists(n["save"].path)
        # processors keep nothing between runs
        assert not hasattr(n["bp"], "result")


def test_param_change_marks_sinks_stale_and_rerun():
    with tempfile.TemporaryDirectory() as tmp:
        g, n = pipeline(tmp)
        eng = Engine(log=lambda *_: None)
        eng.run(g)
        first = n["ram"].result.data.copy()
        p = n["bp"].params
        p.high = 1000
        n["bp"].set_params(p)
        assert n["ram"].state == STALE and n["save"].state == STALE
        assert n["raw"].state == DONE  # upstream untouched
        eng.run(g)
        assert n["ram"].state == DONE
        assert not np.allclose(first, n["ram"].result.data)


def test_sink_is_reused_as_checkpoint():
    with tempfile.TemporaryDirectory() as tmp:
        g, n = pipeline(tmp)
        car = g.add_node(ProcessorNode("Re-reference"))
        ram2 = g.add_node(SinkNode("ram"))
        g.connect(n["ram"], "out", car, "in")
        g.connect(car, "out", ram2, "in")
        eng = Engine(log=lambda *_: None)
        eng.run(g, [n["ram"]])
        calls = []
        eng.log = calls.append
        eng.run(g, [ram2])
        assert not any("Frequency filter" in c for c in calls)  # upstream of the DONE sink not recomputed
        assert ram2.state == DONE


def test_step_order():
    with tempfile.TemporaryDirectory() as tmp:
        g, n = pipeline(tmp)
        eng = Engine(log=lambda *_: None)
        done = []
        while True:
            pending = [o for o in g.output_blocks() if o.state != DONE]
            if not pending:
                break
            assert eng.run(g, [pending[0]]) == []
            done.append(pending[0].id)
        assert set(done) == {n["ram"].id, n["save"].id}


@processor("_ToEpochs", inputs={"in": SignalData}, outputs={"out": EpochedData}, category="_test")
def _to_epochs(p, **inputs):
    x = inputs["in"]
    n = int(x.fs * 0.1)
    k = x.n_samples // n
    return EpochedData(data=x.data[:, :k * n].reshape(x.n_channels, k, n).transpose(1, 0, 2).copy(),
                       epoch_onsets=x.t0 + np.arange(k) * 0.1, **x.inherit())


def test_type_check_and_cycles():
    g = Graph()
    a = g.add_node(ProcessorNode("_ToEpochs"))
    b = g.add_node(ProcessorNode("Frequency filter"))
    try:
        g.connect(a, "out", b, "in")  # EpochedData -> SignalData
        assert False, "expected type mismatch"
    except GraphError:
        pass
    c = g.add_node(ProcessorNode("Frequency filter"))
    g.connect(b, "out", c, "in")
    try:
        g.connect(c, "out", b, "in")
        assert False, "expected cycle"
    except GraphError:
        pass


def test_error_is_reported_on_failing_node_only():
    with tempfile.TemporaryDirectory() as tmp:
        g, n = pipeline(tmp)
        n["sel"].set_params(type(n["sel"].params)(ranges="99-100"))
        errors = Engine(log=lambda *_: None).run(g)
        assert errors and n["sel"].state == ERROR and "99" in n["sel"].error
        assert n["bp"].state != ERROR


def test_epoched_data_flows_through_ram():
    with tempfile.TemporaryDirectory() as tmp:
        g = Graph()
        raw = g.add_node(DataNode(path=write_signal(tmp)))
        ep = g.add_node(ProcessorNode("_ToEpochs"))
        ram = g.add_node(SinkNode("ram"))
        g.connect(raw, "out", ep, "in")
        g.connect(ep, "out", ram, "in")
        assert Engine(log=lambda *_: None).run(g) == []
        assert isinstance(ram.result, EpochedData) and ram.result.n_epochs == 10
        assert ram.summary()["epochs"] == 10


def test_workspace_roundtrip_relative_paths():
    with tempfile.TemporaryDirectory() as tmp:
        g, n = pipeline(tmp)
        Engine(log=lambda *_: None).run(g)
        ws = Workspace(g, os.path.join(tmp, "ws.nimsws"))
        ws.save()
        d = ws.to_dict()
        paths = [nd["path"] for nd in d["graph"]["nodes"] if nd.get("path")]
        assert all(not os.path.isabs(p) for p in paths)
        ws2 = Workspace.load(ws.path)
        g2 = ws2.graph
        assert len(g2.nodes) == 5 and len(g2.links) == 4
        save2 = g2.nodes[n["save"].id]
        ram2 = g2.nodes[n["ram"].id]
        assert save2.state == DONE and save2.result is None  # on disk, loaded lazily
        assert ram2.result is None and ram2.cached_summary  # summary shown without data
        assert g2.nodes[n["bp"].id].params.high == 3000
        # a downstream run uses the saved file instead of recomputing
        car = g2.add_node(ProcessorNode("Re-reference"))
        out = g2.add_node(SinkNode("ram"))
        g2.connect(save2, "out", car, "in")
        g2.connect(car, "out", out, "in")
        log = []
        Engine(log=log.append).run(g2, [out])
        assert out.state == DONE and not any("Frequency filter" in c for c in log)


def test_missing_file_state():
    with tempfile.TemporaryDirectory() as tmp:
        g, n = pipeline(tmp)
        ws = Workspace(g, os.path.join(tmp, "ws.nimsws"))
        ws.save()
        os.remove(n["raw"].path)
        g2 = Workspace.load(ws.path).graph
        assert g2.nodes[n["raw"].id].state == MISSING


def test_group_ungroup_and_template():
    with tempfile.TemporaryDirectory() as tmp:
        g, n = pipeline(tmp)
        eng = Engine(log=lambda *_: None)
        eng.run(g)
        before = n["ram"].result.data.copy()
        grp = grouping.group_nodes(g, {n["sel"].id, n["bp"].id}, title="Prep")
        assert set(grp.inputs()) == {"in1"} and set(grp.outputs()) == {"out1"}
        assert len(g.nodes) == 4  # raw, group, ram, save
        assert n["ram"].state == DONE  # grouping doesn't invalidate
        n["ram"].clear()
        assert eng.run(g) == []
        np.testing.assert_allclose(n["ram"].result.data, before)
        assert "Time editor" in grp.summary()["steps"]

        # changing a param inside the group invalidates sinks outside it
        inner_bp = n["bp"]
        inner_bp.set_params(type(inner_bp.params)(low=500, high=3000))
        assert n["ram"].state == STALE

        tpl = os.path.join(tmp, "prep.nimspipe")
        save_template(grp, tpl)
        g3 = Graph()
        raw3 = g3.add_node(DataNode(path=n["raw"].path))
        grp3 = g3.add_node(load_template(tpl))
        ram3 = g3.add_node(SinkNode("ram"))
        g3.connect(raw3, "out", grp3, "in1")
        g3.connect(grp3, "out1", ram3, "in")
        assert eng.run(g3) == []
        eng.run(g)
        np.testing.assert_allclose(ram3.result.data, n["ram"].result.data)

        # a sink inside a group can be run directly (inputs pulled from outside the group)
        inner_sink = grp.inner.add_node(SinkNode("ram"))
        grp.inner.connect(n["bp"], "out", inner_sink, "in")
        assert eng.run(g, [inner_sink]) == [] and inner_sink.state == DONE
        events = []
        g.listeners.append(lambda ev, **kw: events.append((ev, kw["graph"])))
        inner_sink.clear()
        assert events and events[-1][1] is grp.inner  # inner events bubble up
        grp.inner.remove_node(inner_sink)

        restored = grouping.ungroup(g, grp)
        assert set(restored) == {n["sel"].id, n["bp"].id}
        assert len(g.nodes) == 5 and len(g.links) == 4
        n["ram"].clear()
        assert eng.run(g) == [] and n["ram"].state == DONE


def test_pack_unpack():
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "src")
        os.makedirs(src)
        g, n = pipeline(src)
        Engine(log=lambda *_: None).run(g)
        ws = Workspace(g, os.path.join(src, "ws.nimsws"))
        ws.save()
        pkg = os.path.join(tmp, "p.nimspkg")
        info = pack(ws, pkg, log=lambda *_: None)
        assert info["files"] == 2 and not info["missing"]
        ws_path = unpack(pkg, os.path.join(tmp, "dest"))
        g2 = Workspace.load(ws_path).graph
        raw2 = g2.nodes[n["raw"].id]
        assert raw2.state != MISSING and raw2.path.startswith(os.path.join(tmp, "dest"))
        assert g2.nodes[n["save"].id].state == DONE
        errs = Engine(log=lambda *_: None).run(g2)
        assert errs == []


def test_pack_includes_companion_files():
    import json
    import zipfile
    from nims.framework.graph.package import companions
    with tempfile.TemporaryDirectory() as tmp:
        dat = os.path.join(tmp, "rec.dat")
        open(dat, "wb").write(b"\0" * 8)
        json.dump({"sampling_frequency": 1000}, open(os.path.join(tmp, "rec.json"), "w"))
        assert companions(dat) == [os.path.join(tmp, "rec.json")]
        g = Graph()
        g.add_node(DataNode(path=dat))
        ws = Workspace(g, os.path.join(tmp, "w.nimsws"))
        pkg = os.path.join(tmp, "p.nimspkg")
        pack(ws, pkg, log=lambda *_: None)
        names = zipfile.ZipFile(pkg).namelist()
        assert "data/rec/rec.dat" in names and "data/rec/rec.json" in names
        # Blackrock's .nev (events, units) and NIMS's "<name>.events.csv" go along too
        for name in ("bk.ns5", "bk.ns2", "bk.nev", "tab.csv", "tab.events.csv"):
            open(os.path.join(tmp, name), "wb").write(b"x")
        assert companions(os.path.join(tmp, "bk.ns5")) == [os.path.join(tmp, "bk.nev"), os.path.join(tmp, "bk.ns2")]
        assert companions(os.path.join(tmp, "tab.csv")) == [os.path.join(tmp, "tab.events.csv")]
        g.add_node(DataNode(path=os.path.join(tmp, "bk.ns5")))
        g.add_node(DataNode(path=os.path.join(tmp, "tab.csv")))
        pack(ws, pkg, log=lambda *_: None)
        names = zipfile.ZipFile(pkg).namelist()
        assert {"data/bk/bk.ns5", "data/bk/bk.ns2", "data/bk/bk.nev",
                "data/tab/tab.csv", "data/tab/tab.events.csv"} <= set(names)


def test_a_loop_in_a_workspace_file_is_left_out():
    """Two RAM blocks feeding each other (a hand-edited file): opening keeps the blocks, drops the link that closes
    the loop with the reason, and asking a block's output type no longer recurses forever."""
    g = Graph()
    s1, s2 = g.add_node(SinkNode()), g.add_node(SinkNode())
    d = g.to_dict()
    d["links"] = [{"src": s1.id, "src_port": "out", "dst": s2.id, "dst_port": "in"},
                  {"src": s2.id, "src_port": "out", "dst": s1.id, "dst_port": "in"}]
    loaded = Graph.from_dict(d)
    assert len(loaded.nodes) == 2 and len(loaded.links) == 1
    assert len(loaded.dropped_links) == 1 and "loop" in loaded.dropped_links[0]
    for n in loaded.nodes.values():
        n.outputs()
