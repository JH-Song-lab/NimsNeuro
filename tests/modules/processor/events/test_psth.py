"""PSTH block: counts and rates per bin and per cluster, its table, and its window."""
import os
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import numpy as np
from PySide6.QtWidgets import QApplication

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.warnings import collect
from nims.framework.datatype import ClusterData, DataObject, EventData, SignalData, SpikeData, TableData
from nims.framework.graph import model as M
from nims.framework.graph.engine import Engine
from nims.framework.core.block_plot import plot_of

APP = QApplication.instance() or QApplication([])
load_plugins()
from nims.framework.gui.views import load_views  # noqa: E402

load_views()
FS = 1000.0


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


# --- PSTH -------------------------------------------------------------------------------------------
def spikes_around(events, offsets, channel, extra=()):
    t = np.sort(np.concatenate([np.add.outer(events, offsets).ravel(), np.asarray(extra, float)]))
    return t, np.full(len(t), channel)


def test_psth_counts_and_rates():
    ev = EventData(times=np.arange(10) * 2.0 + 1.0, labels=["s", "t"] * 5)
    t1, c1 = spikes_around(ev.times, [0.012, 0.031, 0.05], 1)        # 0.05 lies exactly on a bin edge
    t2, c2 = spikes_around(ev.times, [-0.04], 2, extra=[0.3, 25.0])  # extras fall outside every window
    times = np.r_[t1, t2]
    order = np.argsort(times)
    sp = SpikeData(fs=FS, channels=[1, 2, 3], spike_channel=np.r_[c1, c2][order],
                   peak_index=np.round(times[order] * FS).astype(np.int64), waveforms=np.zeros((len(times), 4)))
    out = run("PSTH", {"spikes": sp, "events": ev}, before=0.05, after=0.1, bin_ms=10)
    assert list(out) == ["table"]
    table = out["table"]
    p = plot_of(table)                       # what the block window draws
    assert isinstance(table, TableData)
    assert p.units == ["1", "2"] and p.n_trials == 10 and len(p.bin_edges) == 16
    df = table.df
    assert list(df.columns) == ["unit", "channel", "label", "bin_start", "bin_end", "count", "trials", "rate_hz"]
    u1 = df[df.unit == "1"]
    hits = dict(zip(np.round(u1.bin_start, 3), u1["count"]))
    assert hits[0.01] == 10 and hits[0.03] == 10 and hits[0.05] == 10 and u1["count"].sum() == 30
    assert np.allclose(u1.rate_hz[u1["count"] == 10], 10 / (10 * 0.01))  # 100 Hz
    u2 = df[df.unit == "2"]
    assert u2["count"].sum() == 10 and dict(zip(np.round(u2.bin_start, 3), u2["count"]))[-0.04] == 10
    trial, rel = p.spikes_of(0)
    assert len(trial) == 30 and np.allclose(sorted(set(np.round(rel, 4))), [0.012, 0.031, 0.05])
    # split by label, one unit, only one label
    out = run("PSTH", {"spikes": sp, "events": ev}, before=0.05, after=0.1, bin_ms=50, split_labels=True, units="1")
    df = out["table"].df
    assert set(df.label) == {"s", "t"} and set(df.unit) == {"1"} and set(df.trials) == {5}
    assert df[df.label == "s"]["count"].sum() == 15
    out = run("PSTH", {"spikes": sp, "events": ev}, labels="t", bin_ms=50)
    assert plot_of(out["table"]).n_trials == 5 and plot_of(out["table"]).labels() == ["t"]
    assert set(out["table"].df.trials) == {5}
    expect_error(lambda: run("PSTH", {"spikes": sp, "events": ev}, units="9"), "unknown unit", "Units: 1, 2")
    expect_error(lambda: run("PSTH", {"spikes": sp, "events": ev}, labels="zz"), "no events with labels")
    # trials overlapping a bad interval are dropped
    sp.bad_intervals = [[2.9, 3.05]]
    with collect() as w:
        out = run("PSTH", {"spikes": sp, "events": ev}, before=0.05, after=0.1, bin_ms=10)
    assert set(out["table"].df.trials) == {9} and any("bad interval" in m for m in w.messages)
    with tempfile.TemporaryDirectory() as tmp:   # the table saves and loads like any table
        f = os.path.join(tmp, "p.npz")
        out["table"].save(f)
        back = DataObject.load(f)
        assert isinstance(back, TableData) and list(back.df["count"]) == list(out["table"].df["count"])


def test_psth_per_cluster():
    ev = EventData(times=[1.0, 2.0, 3.0], labels=["x"] * 3)
    t = np.array([1.01, 1.02, 2.01, 2.02, 3.01, 3.02, 5.0])
    cl = ClusterData(fs=FS, channels=[4], spike_channel=np.full(7, 4), peak_index=np.round(t * FS).astype(np.int64),
                     waveforms=np.zeros((7, 4)), labels=np.array([0, 1, 0, 1, 0, -1, 1]))
    out = run("PSTH", {"spikes": cl, "events": ev}, before=0.0, after=0.05, bin_ms=50)
    assert list(out["table"].df.unit) == ["4/0", "4/1"] and "cluster" in out["table"].df.columns
    assert list(out["table"].df["count"]) == [3, 2]  # the unclustered spike (-1) is left out
    out = run("PSTH", {"spikes": cl, "events": ev}, before=0.0, after=0.05, bin_ms=50, unit_mode="per channel")
    assert list(out["table"].df.unit) == ["4"] and list(out["table"].df["count"]) == [6]
    assert "cluster" not in out["table"].df.columns
    out = run("PSTH", {"spikes": cl, "events": ev}, before=0.0, after=0.05, bin_ms=50, units="4/1")
    assert list(out["table"].df.unit) == ["4/1"] and plot_of(out["table"]).units == ["4/1"]


def test_events_psth_in_graph():
    g = M.Graph()
    d = g.add_node(M.DataNode())
    d.data = SignalData(data=np.zeros((1, 5000)), fs=FS, channels=[1], event_times=[1.0, 2.0, 3.0],
                        event_labels=["go"] * 3)
    s = g.add_node(M.DataNode())
    t = np.array([1.01, 2.01, 3.01, 3.02])
    s.data = SpikeData(fs=FS, channels=[1], spike_channel=np.ones(4, int), peak_index=np.round(t * FS).astype(int),
                       waveforms=np.zeros((4, 4)))
    ev = g.add_node(M.ProcessorNode("Events", {"source": "From recording"}))
    ps = g.add_node(M.ProcessorNode("PSTH", {"before": 0.0, "after": 0.05, "bin_ms": 50}))
    ram = g.add_node(M.SinkNode("ram"))
    g.connect(d, "out", ev, "in")
    g.connect(s, "out", ps, "spikes")
    g.connect(ev, "out", ps, "events")
    g.connect(ps, "table", ram, "in")
    assert Engine(log=lambda *_: None).run(g) == []
    assert list(ram.result.df["count"]) == [4] and np.isclose(ram.result.df.rate_hz[0], 4 / 3 / 0.05)
