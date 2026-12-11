"""Events (every source), Epochs and Epoch average blocks, on their own and in a pipeline."""
import os
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import numpy as np
from PySide6.QtWidgets import QApplication

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.warnings import collect
from nims.framework.datatype import DataObject, EpochedData, EventData, SignalData
from nims.framework.graph import model as M
from nims.framework.graph.engine import Engine

APP = QApplication.instance() or QApplication([])
load_plugins()
from nims.framework.gui.views import load_views  # noqa: E402

load_views()
FS = 1000.0
CD, TD = "Channel editor", "Time editor"


def sig8(n_ch=8, n=5000, t0=0.0, **kw):
    data = np.arange(n_ch)[:, None] * 1000.0 + np.arange(n)[None, :] / n  # row r → values r*1000 + …
    return SignalData(data=data, fs=FS, channels=list(range(1, n_ch + 1)), t0=t0, **kw)


def run(name, inputs, **params):
    spec = PROCESSORS[name]
    return spec.run(spec.params_cls(**params), inputs)


def expect_error(fn, *fragments):
    try:
        fn()
    except ValueError as e:
        for f in fragments:
            assert f in str(e), (f, str(e))
        return
    raise AssertionError("ValueError expected")


# --- events / epochs ------------------------------------------------------------------------
def test_events_sources():
    x = sig8(n_ch=2, t0=2.0)
    e = run("Events", {"in": x}, times="0.5, 1.0:stim; 1.5:stim\n4.9")["out"]
    assert isinstance(e, EventData) and list(e.times) == [2.5, 3.0, 3.5, 6.9]
    assert e.labels == ["event", "stim", "stim", "event"] and e.label_counts() == {"event": 2, "stim": 2}
    e = run("Events", {"in": None}, times="3, 1:b")["out"]  # no input: absolute, sorted
    assert list(e.times) == [1.0, 3.0] and e.labels == ["b", "event"]
    expect_error(lambda: run("Events", {"in": None}, times="1, x"), 'cannot read "x"')
    e = run("Events", {"in": x}, source="Periodic", interval=1.5, label="tick")["out"]
    assert np.allclose(e.times, [2.0, 3.5, 5.0, 6.5]) and set(e.labels) == {"tick"}
    expect_error(lambda: run("Events", {"in": None}, source="Periodic"), "connect a signal")
    ttl = np.zeros((2, 5000))
    ttl[1, 1000:1100] = 5
    ttl[1, 1150:1160] = 5  # bounce within the min gap
    ttl[1, 3000:3100] = 5
    y = SignalData(data=ttl, fs=FS, channels=[1, 2], channel_names=["x", "TTL"])
    e = run("Events", {"in": y}, source="Threshold", channel="TTL", min_gap=0.5)["out"]
    assert np.allclose(e.times, [1.0, 3.0])
    e = run("Events", {"in": y}, source="Threshold", channel="2", edge="falling", threshold="2.5")["out"]
    assert np.allclose(e.times, [1.1, 1.16, 3.1])
    expect_error(lambda: run("Events", {"in": y}, source="Threshold", channel="9"), "unknown channel")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ev.csv")
        with open(path, "w") as f:
            f.write("time,label\n0.1,a\n0.7\n")
        e = run("Events", {"in": None}, source="File", path=path)["out"]
        assert list(e.times) == [0.1, 0.7] and e.labels == ["a", "event"]
        e.save(os.path.join(tmp, "ev.npz"))
        back = DataObject.load(os.path.join(tmp, "ev.npz"))
        assert isinstance(back, EventData) and back.labels == e.labels and np.allclose(back.times, e.times)


def test_epochs_and_average():
    x = sig8(n_ch=3, t0=2.0, bad_intervals=[[3.0, 3.05]], bad_channels=[2])
    ev = EventData(times=[2.5, 3.0, 3.5, 6.9, 2.05], labels=["a", "b", "b", "a", "a"])
    with collect() as w:
        E = run("Epochs", {"in": x, "events": ev}, before=0.1, after=0.2)["out"]
    assert isinstance(E, EpochedData) and E.data.shape == (2, 3, 300)
    assert list(E.epoch_onsets) == [2.5, 3.5] and E.epoch_labels == ["a", "b"] and E.t_pre == 0.1
    assert any("do not fit" in m for m in w.messages) and any("bad interval" in m for m in w.messages)
    assert np.array_equal(E.data[0], x.data[:, 400:700]) and E.bad_channels == [2]
    assert np.isclose(E.epoch_time()[0], -0.1)
    E = run("Epochs", {"in": x, "events": ev}, before=0.1, after=0.2, labels="b", reject_bad=False,
            baseline="mean before onset")["out"]
    assert E.epoch_labels == ["b", "b"] and np.allclose(E.data[:, :, :100].mean(axis=2), 0)
    expect_error(lambda: run("Epochs", {"in": x, "events": ev}, labels="zzz"), "no events with labels", "a, b")
    F = run("Epochs", {"in": x, "events": None}, length=1.0, step=0.5, reject_bad=False)["out"]
    assert F.n_epochs == 9 and F.t_pre == 0 and np.isclose(F.epoch_onsets[1], 2.5)
    avg = run("Epoch average", {"in": E}, labels="b")["out"]
    assert isinstance(avg, SignalData) and avg.t0 == -0.1 and avg.n_samples == 300
    assert np.allclose(avg.data, E.data.mean(axis=0))
    expect_error(lambda: run("Epoch average", {"in": E}, labels="a"), "no epochs")


def test_events_epochs_in_graph():
    g = M.Graph()
    d = g.add_node(M.DataNode())
    d.data = sig8(n_ch=2)
    ev = g.add_node(M.ProcessorNode("Events", {"source": "Periodic", "interval": 1.0, "start": 0.5}))
    ep = g.add_node(M.ProcessorNode("Epochs", {"before": 0.2, "after": 0.3}))
    av = g.add_node(M.ProcessorNode("Epoch average"))
    ram = g.add_node(M.SinkNode("ram"))
    g.connect(d, "out", ev, "in")
    g.connect(d, "out", ep, "in")
    g.connect(ev, "out", ep, "events")
    g.connect(ep, "out", av, "in")
    g.connect(av, "out", ram, "in")
    assert Engine(log=lambda *_: None).run(g) == []
    assert ram.result.n_samples == 500 and ram.result.t0 == -0.2
    assert "events" in ep.inputs() and "in" in ev.inputs()


def test_threshold_events_through_nan_samples():
    """A NaN in the trigger channel neither hides every event ("auto") nor makes up edges inside a pulse."""
    y = np.zeros(4000, np.float32)
    y[500:1000] = 5.0
    y[2000:2500] = 5.0
    y[550] = np.nan
    x = SignalData(data=y[None], fs=1000.0, channels=[1], t0=100.0)
    spec = PROCESSORS["Events"]
    for level in ("auto", "2.5"):
        with collect():
            ev = spec.run(spec.params_cls(source="Threshold", channel="1", threshold=level), {"in": x})["out"]
        assert np.allclose(ev.times, [100.5, 102.0]), level


def test_set_start_time_events_and_epochs_take_a_recording_left_in_its_file():
    """They read only what they need (lazy): the same result as on the whole recording."""
    from nims.framework.core import memory_guard
    from nims.framework.datatype.lazy import close_files, has_lazy, materialize
    from nims.framework.io.writer_registry import write
    rng = np.random.default_rng(8)
    d = rng.normal(size=(2, 20000)).astype(np.float32)
    d[1, 5000:5100] = 50.0
    d[1, 12000:12100] = 50.0
    x = SignalData(data=d, fs=1000.0, channels=[1, 2], t0=3.0)
    with tempfile.TemporaryDirectory() as tmp:
        path = write(x, os.path.join(tmp, "rec.nwb"), "NWB")
        node = M.DataNode(path=path)
        with memory_guard.pretend(free=0):
            lazy = node.load()
        assert has_lazy(lazy)
        whole = materialize(lazy)
        for name, kw, inputs in (("Set start time", {}, lambda s: {"in": s}),
                                 ("Events", dict(source="Threshold", channel="2", threshold="25"), lambda s: {"in": s}),
                                 ("Epochs", dict(before=0.1, after=0.2),
                                  lambda s: {"in": s, "events": EventData(np.array([5.0, 9.0]), labels=["a", "a"])})):
            spec = PROCESSORS[name]
            assert spec.lazy, name
            with collect():
                a = spec.run(spec.params_cls(**kw), inputs(lazy))["out"]
                b = spec.run(spec.params_cls(**kw), inputs(whole))["out"]
            if hasattr(a, "times") and not hasattr(a, "fs"):
                assert np.array_equal(a.times, b.times), name
            else:
                assert np.array_equal(np.asarray(materialize(a).data), np.asarray(b.data)), name
        node.unload()
        close_files()
