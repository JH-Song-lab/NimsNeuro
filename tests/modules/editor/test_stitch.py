"""Data Editor: Stitch (time) and Stitch (channels) blocks, run through the engine."""
import os
import tempfile

import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.datatype import DataObject, EventData, SignalData
from nims.framework.graph.engine import Engine
from nims.framework.graph.model import DataNode, Graph, ProcessorNode, SinkNode

load_plugins()
FS = 1000.0


def sig(n_ch=3, n=1000, value=0.0, fs=FS, channels=None, t0=0.0, name="", **kw):
    data = np.full((n_ch, n), value, np.float32) + np.arange(n_ch, dtype=np.float32)[:, None] * 0.1  # row r: v+0.1r
    return SignalData(data=data, fs=fs, channels=list(channels or range(1, n_ch + 1)), t0=t0,
                      source={"name": name} if name else {}, **kw)


def run_block(block, xs, **params):
    """Connect xs to block in1..inN, run, return (ram result, processor node, errors)."""
    g = Graph()
    nodes = []
    for x in xs:
        d = g.add_node(DataNode())
        d.data = x
        nodes.append(d)
    spec = PROCESSORS[block]
    proc = g.add_node(ProcessorNode(block, spec.params_cls(**params).__dict__ if params else None))
    for i, d in enumerate(nodes, start=1):
        g.connect(d, "out", proc, f"in{i}")
    assert list(proc.inputs())[-1] == f"in{len(xs) + 1}"  # one free slot more than connected
    ram = g.add_node(SinkNode("ram"))
    g.connect(proc, "out", ram, "in")
    errors = Engine(log=lambda *_: None).run(g)
    return ram.result, proc, errors


# --- Stitch (time) -------------------------------------------------------------------
def test_stitch_time_order_lengths_segments_and_annotations():
    a = sig(n=1000, value=1, t0=5.0, name="a.rhs", bad_intervals=[[5.1, 5.2]], bad_channels=[2])
    b = sig(n=500, value=2, t0=100.0, name="b.rhs", bad_intervals=[[100.4, 100.6]])  # past its end → clipped
    c = sig(n=2000, value=3, t0=0.0, name="c.rhs", bad_intervals=[[1.0, 1.5]], bad_channels=[3])
    y, proc, errors = run_block("Stitch (time)", [a, b, c], mark_joins=False)
    assert errors == [] and proc.warnings == []
    assert y.n_samples == 3500 and y.data.dtype == np.float32 and y.channels == [1, 2, 3]
    assert y.t0 == 5.0
    assert np.all(y.data[0, :1000] == 1) and np.all(y.data[0, 1000:1500] == 2) and np.all(y.data[0, 1500:] == 3)
    assert np.allclose(y.data[2], y.data[0] + 0.2)
    seg = y.header["stitch_segments"]
    assert [s["source"] for s in seg] == ["a.rhs", "b.rhs", "c.rhs"]
    assert np.allclose([(s["start_s"], s["end_s"]) for s in seg], [(5.0, 6.0), (6.0, 6.5), (6.5, 8.5)])
    # a: unchanged, b: 0.4..0.5 of its 0.5 s (clipped), c: 1.0..1.5 after 6.5
    assert np.allclose(y.bad_intervals, [[5.1, 5.2], [6.4, 6.5], [7.5, 8.0]])
    assert sorted(y.bad_channels) == [2, 3]
    assert y.history[-1]["op"] == "Stitch (time)"
    assert a.header == {}  # input untouched


def test_stitch_time_marks_joins():
    xs = [sig(n=1000, value=v) for v in (1, 2, 3)]
    y, proc, errors = run_block("Stitch (time)", xs, mark_joins=True, join_guard_ms=10.0)
    assert errors == []
    assert np.allclose(y.bad_intervals, [[0.99, 1.01], [1.99, 2.01]])
    y, _, _ = run_block("Stitch (time)", xs, mark_joins=True, join_guard_ms=0.0)
    assert y.bad_intervals == []


def test_stitch_time_reorders_channels_and_warns():
    a = sig(n_ch=3, n=100, value=1, channel_names=["A", "B", "C"])
    b = SignalData(data=np.array([[30.0] * 50, [10.0] * 50, [20.0] * 50], np.float32), fs=FS,
                   channels=[3, 1, 2], channel_names=["c", "a", "b"])
    y, proc, errors = run_block("Stitch (time)", [a, b])
    assert errors == []
    assert y.channels == [1, 2, 3] and y.channel_names == ["A", "B", "C"]
    assert np.all(y.data[:, 100:] == np.array([[10.0], [20.0], [30.0]]))
    assert any("order" in w for w in proc.warnings) and any("names differ" in w for w in proc.warnings)


def test_stitch_time_errors_and_single_input():
    _, proc, errors = run_block("Stitch (time)", [sig(), sig(fs=2000.0)])
    assert len(errors) == 1 and "Sampling rates differ" in str(errors[0])
    _, proc, errors = run_block("Stitch (time)", [sig(), sig(n_ch=4, channels=[1, 2, 5, 6])])
    assert len(errors) == 1 and "in2" in str(errors[0]) and "[3]" in str(errors[0]) and "[5, 6]" in str(errors[0])
    x = sig(n=300, bad_intervals=[[0.1, 0.2]])
    y, proc, errors = run_block("Stitch (time)", [x])
    assert errors == [] and y.n_samples == 300 and np.allclose(y.data, x.data)
    assert y.bad_intervals == [[0.1, 0.2]] and any("one input" in w for w in proc.warnings)


def test_stitch_time_result_survives_save():
    y, _, _ = run_block("Stitch (time)", [sig(n=100), sig(n=100, bad_intervals=[[0.01, 0.02]])])
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "s.npz")
        y.save(path)
        z = DataObject.load(path)
        assert z.n_samples == 200 and np.allclose(z.bad_intervals, y.bad_intervals)
        assert len(z.header["stitch_segments"]) == 2


# --- Stitch (channels) ------------------------------------------------------------------
def test_stitch_channels_order_ids_and_annotations():
    a = sig(n_ch=2, n=1000, value=1, channels=[1, 2], bad_channels=[2], bad_intervals=[[0.1, 0.2]])
    b = sig(n_ch=3, n=1000, value=2, channels=[10, 11, 12], bad_channels=[11], channel_names=["x", "y", "z"])
    c = sig(n_ch=1, n=1000, value=3, channels=[20], bad_intervals=[[0.5, 0.6]])
    y, proc, errors = run_block("Stitch (channels)", [a, b, c])
    assert errors == [] and proc.warnings == []
    assert y.channels == [1, 2, 10, 11, 12, 20] and y.n_samples == 1000 and y.data.dtype == np.float32
    assert list(np.round(y.data[:, 0], 3)) == [1.0, 1.1, 2.0, 2.1, 2.2, 3.0]
    assert y.channel_names == ["", "", "x", "y", "z", ""]
    assert y.bad_channels == [2, 11] and np.allclose(y.bad_intervals, [[0.1, 0.2], [0.5, 0.6]])
    assert [m["channels"] for m in y.header["stitch_channels"]] == [[1, 2], [10, 11, 12], [20]]


def test_stitch_channels_duplicate_ids():
    a = sig(n_ch=2, bad_channels=[2])
    b = sig(n_ch=2, bad_channels=[1])
    y, proc, errors = run_block("Stitch (channels)", [a, b])  # default: renumber when duplicated
    assert errors == [] and y.channels == [1, 2, 3, 4]
    assert y.channel_names == ["in1:1", "in1:2", "in2:1", "in2:2"] and sorted(y.bad_channels) == [2, 3]
    assert any("renumbered" in w for w in proc.warnings)
    _, _, errors = run_block("Stitch (channels)", [a, b], ids="Keep (must be unique)")
    assert len(errors) == 1 and "[1, 2]" in str(errors[0])
    y, _, errors = run_block("Stitch (channels)", [sig(n_ch=1, channels=[7]), sig(n_ch=1, channels=[9])],
                             ids="Renumber 1..N")
    assert errors == [] and y.channels == [1, 2] and y.channel_names == ["in1:7", "in2:9"]


def test_stitch_channels_length_mismatch_modes():
    a, b, c = sig(n_ch=1, n=1000, value=1), sig(n_ch=1, n=800, value=2, channels=[2]), \
        sig(n_ch=1, n=1200, value=3, channels=[3])
    y, proc, errors = run_block("Stitch (channels)", [a, b, c])  # default truncate
    assert errors == [] and y.n_samples == 800
    assert any("truncated" in w and "in3: -400" in w for w in proc.warnings)
    y, proc, errors = run_block("Stitch (channels)", [a, b, c], length_mismatch="Pad with zeros")
    assert errors == [] and y.n_samples == 1200
    assert np.all(y.data[1, 800:] == 0) and np.all(y.data[1, :800] == 2) and np.all(y.data[2] == 3)
    assert any("padded" in w and "in2: +400" in w for w in proc.warnings)
    _, _, errors = run_block("Stitch (channels)", [a, b, c], length_mismatch="Error")
    assert len(errors) == 1 and "different lengths" in str(errors[0])


def test_stitch_channels_fs_and_t0_mismatch():
    _, _, errors = run_block("Stitch (channels)", [sig(n_ch=1), sig(n_ch=1, channels=[2], fs=500.0)])
    assert len(errors) == 1 and "Sampling rates differ" in str(errors[0])
    b = sig(n_ch=1, channels=[2], t0=2.0, bad_intervals=[[2.1, 2.2]])
    y, proc, errors = run_block("Stitch (channels)", [sig(n_ch=1, t0=1.0), b])
    assert errors == [] and y.t0 == 1.0 and any("Start times differ" in w for w in proc.warnings)
    assert np.allclose(y.bad_intervals, [[1.1, 1.2]])  # moved onto in1's clock (sample-aligned)


def test_stitch_time_moves_and_joins_the_events_of_every_input():
    a = sig(n=1000, t0=5.0, events=EventData([5.5, 5.9], durations=[0.0, 0.5], kinds=["TTL", "trial"],
                                             labels=["a", "t1"]))  # t1 runs past a's end (6 s)
    b = sig(n=500, t0=100.0, events=EventData([99.0, 100.25], kinds=["TTL", "TTL"], labels=["before", "b"]))
    c = sig(n=1000, t0=0.0)
    y, proc, errors = run_block("Stitch (time)", [a, b, c], mark_joins=False)
    assert errors == []
    assert np.allclose(y.events.times, [5.5, 5.9, 6.25]) and y.events.labels == ["a", "t1", "b"]
    assert np.allclose(y.events.durations, [0.0, 0.1, 0.0]) and y.events.kinds == ["TTL", "trial", "TTL"]
    assert any("cut to it" in m and "in1: 1" in m for m in proc.warnings)
    assert any("left out" in m and "in2: 1" in m for m in proc.warnings)


def test_stitch_channels_joins_events_once_on_in1_clock():
    """Two recordings of one session: the shared trigger is kept once, each file's own events are kept,
    in2's events move onto in1's clock, and an event past the (truncated) end is dropped."""
    a = sig(n=1000, t0=10.0, events=EventData([10.2, 10.5, 10.5], kinds=["TTL"] * 3, labels=["go", "x", "x"]))
    b = sig(n=800, t0=10.0, channels=[4, 5, 6],
            events=EventData([10.2 + 0.4 / FS, 10.3, 10.95], kinds=["TTL", "key", "TTL"], labels=["go", "a", "late"]))
    c = sig(n=900, t0=20.0, channels=[7, 8, 9], events=EventData([20.6], durations=[0.5], kinds=["trial"],
                                                                 labels=["t"]))
    y, proc, errors = run_block("Stitch (channels)", [a, b, c])
    assert errors == [] and y.n_samples == 800  # truncated to b's length: 10.0 .. 10.8 s
    ev = y.events
    assert np.allclose(ev.times, [10.2, 10.3, 10.5, 10.5, 10.6]) and ev.labels == ["go", "a", "x", "x", "t"]
    assert ev.kinds == ["TTL", "key", "TTL", "TTL", "trial"]  # in1's own repeated "x" stays twice
    assert np.allclose(ev.durations, [0, 0, 0, 0, 0.2])  # c's trial 10.6–11.1 on in1's clock, cut at 10.8
    assert any("1 event(s) already in an earlier input" in m for m in proc.warnings)
    assert any("1 event(s) running over" in m for m in proc.warnings)
    assert any("1 event(s) outside the output" in m for m in proc.warnings)


def test_stitch_channels_renumbers_channel_events():
    a = sig(n=1000, events=EventData([0.1, 0.2], labels=["stim", "trig"], channels=[2, None]))
    b = sig(n=1000, events=EventData([0.1, 0.2, 0.3], labels=["stim", "trig", "stim"], channels=[2, None, 9]))
    y, proc, errors = run_block("Stitch (channels)", [a, b])  # ids 1-3 twice: renumbered 1..6
    assert errors == [] and y.channels == [1, 2, 3, 4, 5, 6]
    ev = y.events  # in2's channel 2 is channel 5 now, so its stim is no duplicate of in1's; the trigger is
    assert np.allclose(ev.times, [0.1, 0.1, 0.2]) and ev.labels == ["stim", "stim", "trig"]
    assert ev.event_channels == [2, 5, None]
    assert any("1 event(s) already in an earlier input" in m for m in proc.warnings)
    assert any("1 event(s) of channels not in their recording" in m for m in proc.warnings)  # channel 9
