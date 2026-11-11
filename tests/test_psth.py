"""PSTH block: its one table (per bin / per unit), old saved settings and workspaces (with a link from the
removed "psth" output), and its window — settings next to the raster + histogram, live redraw, unit /
label pickers, figure export (offscreen GUI). Counts per bin are tested in test_events_more.py."""
import json
import os
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import numpy as np
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QApplication

from nims.core import load_plugins
from nims.core.registry import PROCESSORS
from nims.data import ClusterData, EventData, SpikeData, TableData
from nims.graph import model as M
from nims.graph.engine import Engine
from nims.graph.serialize import Workspace
from nims.processing._block_plot import plot_of

APP = QApplication.instance() or QApplication([])
load_plugins()

from nims.gui.main_window import MainWindow  # noqa: E402  (needs the QApplication)

FS = 1000.0


def run(**params) -> TableData:
    spec = PROCESSORS["PSTH"]
    inputs = params.pop("inputs")
    out = spec.run(spec.params_cls(**params), inputs)
    assert list(out) == ["table"]
    return out["table"]


def pump(cond=lambda: False, timeout=5.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        APP.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    APP.processEvents()
    return bool(cond())


def spikes(events, offsets, channel=1, extra=()):
    t = np.sort(np.concatenate([np.add.outer(events, offsets).ravel(), np.asarray(extra, float)]))
    return SpikeData(fs=FS, channels=[channel], spike_channel=np.full(len(t), channel),
                     peak_index=np.round(t * FS).astype(np.int64), waveforms=np.zeros((len(t), 4)))


def test_per_unit_table_baseline_response_peak():
    ev = EventData(times=np.arange(10) * 2.0 + 1.0, labels=["s", "t"] * 5)
    # per trial: one spike 20 ms before, three after (12, 14 and 31 ms)
    sp = spikes(ev.times, [-0.02, 0.012, 0.014, 0.031])
    t = run(inputs={"spikes": sp, "events": ev}, before=0.05, after=0.1, bin_ms=10, rows="per unit")
    assert t.columns == ["unit", "channel", "label", "trials", "spikes", "baseline_hz", "response_hz", "peak_hz",
                         "peak_latency_ms"]
    row = t.df.iloc[0]
    assert len(t.df) == 1 and row["unit"] == "1" and row["label"] == "all" and row["trials"] == 10
    assert row["spikes"] == 40
    assert np.isclose(row["baseline_hz"], 10 / (10 * 0.05))         # 20 Hz
    assert np.isclose(row["response_hz"], 30 / (10 * 0.1))          # 30 Hz
    assert np.isclose(row["peak_hz"], 20 / (10 * 0.01))             # 2 spikes per trial in 10–20 ms: 200 Hz
    assert row["peak_latency_ms"] == 15.0                           # middle of that bin
    # the same numbers as the per bin table
    bins = run(inputs={"spikes": sp, "events": ev}, before=0.05, after=0.1, bin_ms=10).df
    assert np.isclose(bins.rate_hz.max(), row["peak_hz"]) and bins["count"].sum() == row["spikes"]
    # one row per label; no window before the event: no baseline
    t = run(inputs={"spikes": sp, "events": ev}, before=0.0, after=0.1, bin_ms=10, rows="per unit",
            split_labels=True)
    assert list(t.df.label) == ["s", "t"] and set(t.df.trials) == {5} and t.df.baseline_hz.isna().all()
    # no spikes after the event: peak 0, latency empty
    t = run(inputs={"spikes": spikes(ev.times, [-0.02]), "events": ev}, before=0.05, after=0.1, rows="per unit")
    assert t.df.peak_hz.iloc[0] == 0 and np.isnan(t.df.peak_latency_ms.iloc[0]) and t.df.response_hz.iloc[0] == 0
    # clusters: one row per cluster, with the cluster column
    ev = EventData(times=[1.0, 2.0, 3.0], labels=["x"] * 3)
    times = np.array([1.01, 1.02, 2.01, 2.02, 3.01, 3.02])
    cl = ClusterData(fs=FS, channels=[4], spike_channel=np.full(6, 4), peak_index=np.round(times * FS).astype(np.int64),
                     waveforms=np.zeros((6, 4)), labels=np.array([0, 1, 0, 1, 0, 1]))
    t = run(inputs={"spikes": cl, "events": ev}, before=0.0, after=0.05, bin_ms=10, rows="per unit")
    assert list(t.df.unit) == ["4/0", "4/1"] and list(t.df.cluster) == [0, 1] and list(t.df.spikes) == [3, 3]
    assert list(t.df.peak_latency_ms) == [15.0, 25.0]


def test_table_only_and_the_window_data():
    assert list(PROCESSORS["PSTH"].outputs) == ["table"]
    ev = EventData(times=[1.0, 2.0, 3.0], labels=["a", "b", "a"])
    t = run(inputs={"spikes": spikes(ev.times, [0.01, 0.02]), "events": ev}, before=0.1, after=0.1, bin_ms=10)
    v = plot_of(t)
    assert v.units == ["1"] and v.n_trials == 3 and v.labels() == ["a", "b"] and len(v.bin_edges) == 21
    counts, n = v.histogram(0, ["a"])
    assert n == 2 and counts.sum() == 4
    assert np.allclose(v.rate(0)[v.rate(0) > 0], 3 / (3 * 0.01))           # 3 spikes in 3 trials of 10 ms


def test_old_settings_and_old_workspace_with_a_psth_link():
    old = {"before": 0.1, "after": 0.2, "bin_ms": 5, "labels": "", "split_labels": True, "units": "",
           "unit_mode": "per cluster", "reject_bad": False}
    n = M.ProcessorNode("PSTH", old)
    assert n.params.rows == "per bin" and n.params.bin_ms == 5.0 and n.params.split_labels
    ev = EventData(times=[1.0, 2.0], labels=["x", "x"])
    graph = {"nodes": [{"type": "processor", "id": "p", "processor": "PSTH", "params": old, "title": "PSTH",
                        "pos": [0, 0]},
                       {"type": "sink", "id": "a", "mode": "ram", "pos": [300, 0]},
                       {"type": "sink", "id": "b", "mode": "ram", "pos": [300, 120]}],
             "links": [{"id": "l1", "src": "p", "src_port": "psth", "dst": "a", "dst_port": "in"},
                       {"id": "l2", "src": "p", "src_port": "table", "dst": "b", "dst_port": "in"}]}
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "old.nimsws")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"format": "nims-workspace", "version": 1, "graph": graph}, f)
        ws = Workspace.load(path)
        g = ws.graph
        assert g.nodes["p"].params.rows == "per bin"
        # the link from the removed "psth" output is left out (and reported); the one from the table works
        assert [l.src_port for l in g.links.values()] == ["table"]
        dropped = g.all_dropped_links()
        assert len(dropped) == 1 and dropped[0].startswith("PSTH.psth → ")
        sp, evn = g.add_node(M.DataNode()), g.add_node(M.DataNode())
        sp.data, evn.data = spikes(ev.times, [0.01]), ev
        g.connect(sp, "out", g.nodes["p"], "spikes")
        g.connect(evn, "out", g.nodes["p"], "events")
        Engine(log=lambda *_: None).run(g)
        assert isinstance(g.nodes["b"].result, TableData) and g.nodes["b"].result.df["count"].sum() == 2
        assert g.nodes["a"].result is None
        # the GUI opens it too; the stale link is not drawn
        w = MainWindow()
        w.show()
        try:
            w.open_workspace(path)
            assert len(w.ws.graph.nodes) == 3
            assert [li.link.src_port for li in w.scene.link_items.values()] == ["table"]
            assert "removed 1 link(s) from outputs that no longer exist" in w.log_view.toPlainText()
        finally:
            w.dirty = False
            w.live.wait(5000)
            w.close()
            pump(timeout=0.05)


def _bars(plot):
    import pyqtgraph as pg
    return [i for i in plot.plotItem.items if isinstance(i, pg.BarGraphItem)]


def _ticks(plot):
    import pyqtgraph as pg
    return [c for c in plot.plotItem.listDataItems()
            if isinstance(c, pg.PlotDataItem) and c.xData is not None and len(c.xData)]


def test_window_raster_histogram_live_and_export():
    from nims.gui.figures import find_plots, save_figure
    ev = EventData(times=np.arange(6) * 1.0 + 0.5, labels=["s", "t"] * 3)
    t = np.sort(np.r_[np.add.outer(ev.times, [0.01, 0.02]).ravel(), ev.times[1::2] + 0.05])
    sp = SpikeData(fs=FS, channels=[1, 2], spike_channel=np.r_[np.ones(len(t), int), [2]],
                   peak_index=np.round(np.r_[t, 4.0] * FS).astype(np.int64), waveforms=np.zeros((len(t) + 1, 4)))
    w = MainWindow()
    w.resize(1200, 800)
    w.show()
    win = None
    try:
        s, e = w.graph.add_node(M.DataNode()), w.graph.add_node(M.DataNode())
        s.data, e.data = sp, ev
        node = w.add_processor("PSTH", QPointF(250, 0))
        w.graph.connect(s, "out", node, "spikes")
        w.graph.connect(e, "out", node, "events")
        node.set_params(PROCESSORS["PSTH"].params_cls(before=0.1, after=0.1, bin_ms=10))
        w.on_double_click(node)
        win = w._viewer_windows[node.id]
        assert type(win).__name__ == "PsthWindow"
        assert pump(lambda: win.view is not None, 10)
        assert "units" in win.controls and "rows" in win.controls     # the settings form is there
        assert [win.unit_combo.itemText(i) for i in range(win.unit_combo.count())] == ["1", "2"]
        assert [win.label_combo.itemText(i) for i in range(win.label_combo.count())] == ["all", "s", "t"]
        assert "6 trials" in win.info.text() and "15 spikes" in win.info.text()
        assert len(_bars(win.hist)) == 1 and len(_ticks(win.raster)) == 2        # a tick colour per label
        assert len(_ticks(win.hist)) == 2                                         # a line per label over the bars
        win.label_combo.setCurrentText("t")
        assert "3 trials" in win.info.text() and "9 spikes" in win.info.text()
        assert len(_ticks(win.raster)) == 1 and not _ticks(win.hist)
        # a block setting changed in the window: recomputed, redrawn, unit and label kept
        draws = win.draws
        win.set_field("bin_ms", 50.0)
        assert pump(lambda: win.draws > draws and "bin 50 ms" in win.info.text(), 10)
        assert win.label_combo.currentText() == "t"
        assert len(_bars(win.hist)[0].opts["height"]) == 4
        win.set_field("units", ["2"])
        assert pump(lambda: win.unit_combo.count() == 1, 10) and win.unit_combo.currentText() == "2"
        win.set_field("rows", "per unit")
        assert pump(lambda: "baseline_hz" in win.result_text(), 10), win.result_text()
        # Export figure…: raster and histogram
        assert win.export_button.isVisible()
        plots = find_plots(win)
        assert len(plots) == 2
        with tempfile.TemporaryDirectory() as tmp:
            for k in range(2):
                assert os.path.getsize(save_figure(win, os.path.join(tmp, f"p{k}.png"), k)) > 1000
        from nims.gui.figures.extract import extract
        from nims.gui.figures.render import preview_png
        from nims.gui.figures.style import FigureStyle
        for _, item in plots:
            assert preview_png(extract(item), FigureStyle(), 400, 300)[1:4] == b"PNG"
    finally:
        if win is not None:
            win.close()
        w.dirty = False
        w.live.wait(5000)
        w.close()
        pump(timeout=0.05)
