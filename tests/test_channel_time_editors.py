"""Data Editor: Channel editor and Time editor blocks (param-dependent outputs, annotations, errors)."""
import os
import tempfile

import numpy as np

from nims.core import load_plugins
from nims.core.registry import PROCESSORS
from nims.core.warnings import collect
from nims.data import SignalData
from nims.graph.engine import Engine
from nims.graph.model import DataNode, Graph, ProcessorNode, SinkNode
from nims.graph.serialize import Workspace

load_plugins()
FS = 1000.0
CD = "Channel editor"
TD = "Time editor"


def sig(n_ch=20, n=5000, t0=0.0):
    data = np.arange(n_ch)[:, None] * 1000.0 + np.arange(n)[None, :] / n  # row r → values r*1000 + …
    return SignalData(data=data.astype(np.float64), fs=FS, channels=list(range(1, n_ch + 1)), t0=t0)


def run_block(name, data, **params):
    spec = PROCESSORS[name]
    return spec.run(spec.params_cls(**params), {"in": data})


def expect_error(fn, *fragments):
    try:
        fn()
    except ValueError as e:
        for f in fragments:
            assert f in str(e), (f, str(e))
        return str(e)
    raise AssertionError("ValueError expected")


def pipeline(name, data, **params):
    g = Graph()
    d = g.add_node(DataNode())
    d.data = data
    b = g.add_node(ProcessorNode(name, params))
    g.connect(d, "out", b, "in")
    return g, d, b


def row_ids(y):
    return [int(round(v // 1000)) + 1 for v in y.data[:, 0]]  # original channel id of each row


# --- Channel editor ---------------------------------------------------------------
def test_channel_divider_registered_and_ports_follow_groups():
    spec = PROCESSORS[CD]
    assert spec.category == "Data Editor"
    P = spec.params_cls
    assert list(spec.outputs_for(P())) == ["out1"]
    assert list(spec.outputs_for(P(groups="1-8; 9-16; 20,18,19"))) == ["out1", "out2", "out3"]
    assert list(spec.outputs_for(P(groups="1-8; 9-16", rest=True))) == ["out1", "out2", "out3"]
    # half-typed / garbage text never raises and keeps a sensible port count
    for text in ["", ";", "1-8; 9-", "1-8;;", "abc", "1-8; x-y; 3", None]:
        outs = spec.outputs_for(P(groups=text))
        assert len(outs) >= 1
    assert len(spec.outputs_for(P(groups="1-8; 9-"))) == 2
    assert len(spec.outputs_for(P(groups=""))) == 1


def test_channel_divider_groups_order_and_copy():
    x = sig()
    out = run_block(CD, x, groups="1-8; 9-16; 20,18,19; 3")
    assert list(out) == ["out1", "out2", "out3", "out4"]
    assert out["out1"].channels == list(range(1, 9)) and row_ids(out["out1"]) == list(range(1, 9))
    assert out["out2"].channels == list(range(9, 17))
    assert out["out3"].channels == [20, 18, 19] and row_ids(out["out3"]) == [20, 18, 19]
    assert out["out4"].channels == [3]  # channel 3 copied into two outputs
    assert out["out1"].history[-1]["op"] == CD and out["out3"].history[-1]["channels"] == [20, 18, 19]
    assert out["out1"].t0 == x.t0 and out["out1"].n_samples == x.n_samples
    all_ = run_block(CD, x)["out1"]
    assert all_.channels == x.channels and np.array_equal(all_.data, x.data)


def test_channel_divider_rename_renumber_rest_and_bad_channels():
    x = sig(n_ch=6)
    x.channel_names = [f"e{i}" for i in range(1, 7)]
    x.bad_channels = [2, 5]
    x.bad_intervals = [[1.0, 1.5]]
    out = run_block(CD, x, groups="5,2; 3", rename="2=Ref, 3=CA1a", renumber=True, rest=True)
    a, b, rest = out["out1"], out["out2"], out["out3"]
    assert a.channels == [1, 2] and row_ids(a) == [5, 2]
    assert a.channel_names == ["e5", "Ref"]
    assert a.bad_channels == [1, 2]            # 5→1 and 2→2, both bad
    assert b.channels == [1] and b.channel_names == ["CA1a"] and b.bad_channels == []
    assert rest.channels == [1, 2, 3] and row_ids(rest) == [1, 4, 6] and rest.bad_channels == []
    for y in out.values():
        assert y.bad_intervals == [[1.0, 1.5]]
    # no renumbering: ids and bad marks unchanged; unnamed input gets names only where renamed
    y = run_block(CD, sig(n_ch=6), groups="2,1", rename="1=Ref")["out1"]
    assert y.channels == [2, 1] and y.channel_names == ["", "Ref"]
    assert y.channel_label(1) == "1 (Ref)"
    # renumbering keeps the original id as name when there is none
    y = run_block(CD, sig(n_ch=6), groups="6,4", renumber=True)["out1"]
    assert y.channels == [1, 2] and y.channel_names == ["6", "4"] and y.channel_label(0) == "1 (6)"


def test_channel_divider_errors_and_warnings():
    x = sig(n_ch=8)
    expect_error(lambda: run_block(CD, x, groups="1-4; 7-10"), "unknown channel ids", "output 2", "9, 10")
    expect_error(lambda: run_block(CD, x, groups="1-4; 5-"), "output 2", 'cannot read "5-"')
    expect_error(lambda: run_block(CD, x, rename="1Ref"), 'rename entry "1Ref"')
    expect_error(lambda: run_block(CD, x, rename="42=X"), "unknown channel ids", "42")
    expect_error(lambda: run_block(CD, x, groups="1,1,2"), "appear twice", "[1]")
    assert run_block(CD, x, groups="1,1,2", renumber=True)["out1"].channels == [1, 2, 3]
    with collect() as w:
        out = run_block(CD, x, groups="all", rest=True)
    assert out["out2"].n_channels == 0 and any("rest output" in m for m in w.messages)


def test_channel_divider_in_graph_outputs_change_and_unconnected_ignored():
    g, d, cd = pipeline(CD, sig(), groups="1-4; 5-8; 9-12")
    assert list(cd.outputs()) == ["out1", "out2", "out3"]
    ram = g.add_node(SinkNode("ram"))
    g.connect(cd, "out2", ram, "in")  # out1 and out3 unconnected → dropped
    eng = Engine(log=lambda *_: None)
    assert eng.run(g) == []
    assert ram.result.channels == [5, 6, 7, 8]
    # fewer groups: the link from a vanished port is removed; the remaining one updates
    ram3 = g.add_node(SinkNode("ram"))
    g.connect(cd, "out3", ram3, "in")
    cd.set_params(PROCESSORS[CD].params_cls(groups="1-4; 16,15"))
    assert list(cd.outputs()) == ["out1", "out2"] and len(g.output_links(cd)) == 1
    assert eng.run(g, [ram]) == []
    assert ram.result.channels == [16, 15]
    # parse errors surface as a block error with the message
    cd.set_params(PROCESSORS[CD].params_cls(groups="1-4; 99"))
    errs = eng.run(g, [ram])
    assert errs and "unknown channel ids" in str(errs[0]) and "99" in str(errs[0])


def test_channel_divider_workspace_roundtrip():
    g, d, cd = pipeline(CD, sig(), groups="1-2; 3-4; 5", renumber=True)
    ram = g.add_node(SinkNode("ram"))
    g.connect(cd, "out3", ram, "in")
    with tempfile.TemporaryDirectory() as tmp:
        ws = Workspace(g, os.path.join(tmp, "w.nimsws"))
        ws.save()
        g2 = Workspace.load(ws.path).graph
    n = [n for n in g2.nodes.values() if isinstance(n, ProcessorNode)][0]
    assert list(n.outputs()) == ["out1", "out2", "out3"] and n.params.renumber is True
    assert [l.src_port for l in g2.output_links(n)] == ["out3"]


# --- Time editor ------------------------------------------------------------------
def test_time_editor_ports_follow_params():
    spec = PROCESSORS[TD]
    assert spec.category == "Data Editor"
    P = spec.params_cls
    assert list(spec.outputs_for(P())) == ["out1"]
    assert len(spec.outputs_for(P(ranges="0-1; 1-2; 3-end"))) == 3
    assert len(spec.outputs_for(P(ranges="0-1, 1-2"))) == 2
    assert len(spec.outputs_for(P(mode="Equal parts", parts=4))) == 4
    assert len(spec.outputs_for(P(mode="Fixed length", parts=3, length=1.0))) == 3
    for bad in [P(ranges=""), P(ranges="0-"), P(ranges="garbage;;"), P(mode="Equal parts", parts=0),
                P(mode="Equal parts", parts=-3), P(mode="Fixed length", parts="x")]:
        assert len(spec.outputs_for(bad)) >= 1
    assert len(spec.outputs_for(P(mode="Equal parts", parts=10 ** 6))) == 256


def test_time_editor_ranges_t0_and_annotations():
    x = sig(n_ch=3, n=5000, t0=100.0)   # 5 s starting at absolute 100 s
    x.bad_intervals = [[100.5, 101.2], [103.9, 104.1], [104.8, 106.0]]
    x.bad_channels = [2]
    out = run_block(TD, x, ranges="0-1; 1-2.5; 3.5-end")
    a, b, c = out["out1"], out["out2"], out["out3"]
    assert (a.t0, a.n_samples) == (100.0, 1000) and (b.t0, b.n_samples) == (101.0, 1500)
    assert c.t0 == 103.5 and c.n_samples == 1500
    assert np.array_equal(b.data, x.data[:, 1000:2500])
    assert np.allclose(b.time()[0], 101.0) and np.allclose(c.time()[-1], x.time()[-1])
    assert a.bad_intervals == [[100.5, 101.0]]
    assert b.bad_intervals == [[101.0, 101.2]]
    assert c.bad_intervals == [[103.9, 104.1], [104.8, 105.0]]
    assert all(y.bad_channels == [2] and y.channels == x.channels for y in out.values())
    assert c.history[-1]["op"] == TD and c.history[-1]["t_start"] == 3.5
    # empty end means "end"
    assert run_block(TD, x, ranges="4-")["out1"].n_samples == 1000


def test_time_editor_equal_parts_and_fixed_length():
    x = sig(n_ch=2, n=5000, t0=10.0)
    out = run_block(TD, x, mode="Equal parts", parts=3)
    lens = [out[f"out{i}"].n_samples for i in (1, 2, 3)]
    assert sum(lens) == 5000 and max(lens) - min(lens) <= 1
    assert np.array_equal(np.concatenate([out[f"out{i}"].data for i in (1, 2, 3)], axis=1), x.data)
    assert out["out2"].t0 == 10.0 + lens[0] / FS
    with collect() as w:
        out = run_block(TD, x, mode="Fixed length", parts=2, length=2.0)
    assert [y.n_samples for y in out.values()] == [2000, 2000] and out["out2"].t0 == 12.0
    assert any("not in any segment" in m for m in w.messages)
    with collect() as w:
        out = run_block(TD, x, mode="Fixed length", parts=3, length=2.0)
    assert out["out3"].n_samples == 1000 and any("shortened" in m for m in w.messages)
    expect_error(lambda: run_block(TD, x, mode="Fixed length", parts=4, length=2.0),
                 "segment 4", "at most 3 parts")
    expect_error(lambda: run_block(TD, x, mode="Fixed length", parts=1, length=0.0), "shorter than one sample")
    expect_error(lambda: run_block(TD, sig(n=3), mode="Equal parts", parts=5), "3 samples into 5 parts")


def test_time_editor_errors_and_clipping():
    x = sig(n_ch=2, n=5000)
    with collect() as w:
        y = run_block(TD, x, ranges="4-10")["out1"]
    assert y.n_samples == 1000 and any("clipped" in m for m in w.messages)
    expect_error(lambda: run_block(TD, x, ranges="6-8"), "range 1", "starts after the end")
    expect_error(lambda: run_block(TD, x, ranges="0-1; 2-1"), "range 2", "empty")
    expect_error(lambda: run_block(TD, x, ranges="0-1; abc"), 'cannot read range 2 "abc"')
    expect_error(lambda: run_block(TD, x, ranges=""), "no ranges")
    expect_error(lambda: run_block(TD, x, ranges="0-0.0001"), "shorter than one sample")
    expect_error(lambda: run_block(TD, x, mode="Bogus"), "unknown mode")


def test_time_editor_in_graph_outputs_change_and_unconnected_ignored():
    x = sig(n_ch=2, n=5000, t0=2.0)
    g, d, td = pipeline(TD, x, ranges="0-1; 1-2; 2-3")
    rams = [g.add_node(SinkNode("ram")) for _ in range(3)]
    for i, r in enumerate(rams):
        g.connect(td, f"out{i + 1}", r, "in")
    eng = Engine(log=lambda *_: None)
    assert eng.run(g) == []
    assert [r.result.t0 for r in rams] == [2.0, 3.0, 4.0]
    td.set_params(PROCESSORS[TD].params_cls(mode="Equal parts", parts=2))
    assert list(td.outputs()) == ["out1", "out2"] and len(g.output_links(td)) == 2
    assert eng.run(g, rams[:2]) == []
    assert [r.result.n_samples for r in rams[:2]] == [2500, 2500] and rams[1].result.t0 == 4.5
    # only one output connected: the other segment is simply not used downstream
    g.disconnect(g.output_links(td, "out1")[0])
    assert eng.run(g, [rams[1]]) == [] and rams[1].result.t0 == 4.5
    td.set_params(PROCESSORS[TD].params_cls(ranges="0-1; 9-10"))
    errs = eng.run(g, [rams[1]])
    assert errs and "starts after the end" in str(errs[0])


# --- Set start time --------------------------------------------------------------------
def test_set_start_time_moves_t0_events_and_bad_intervals():
    x = sig(n_ch=3, n=4000, t0=1609.45)
    x.event_times = np.array([1610.0, 1611.5])
    x.event_labels = ["touch", "touch"]
    x.bad_intervals = [[1609.5, 1609.75]]
    x.bad_channels = [2]
    y = run_block("Set start time", x)["out"]
    assert y.t0 == 0.0 and np.array_equal(y.data, x.data) and y.fs == x.fs
    assert np.allclose(y.event_times, [0.55, 2.05]) and y.event_labels == ["touch", "touch"]
    assert np.allclose(y.bad_intervals, [[0.05, 0.3]]) and y.bad_channels == [2]
    assert y.history[-1]["op"] == "Set start time" and abs(y.history[-1]["shift_s"] + 1609.45) < 1e-9
    assert x.t0 == 1609.45 and np.allclose(x.event_times, [1610.0, 1611.5])  # input untouched
    z = run_block("Set start time", y, start=10.0)["out"]
    assert z.t0 == 10.0 and np.allclose(z.event_times, [10.55, 12.05]) and np.allclose(z.bad_intervals, [[10.05, 10.3]])
