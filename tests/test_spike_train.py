"""Spike-train blocks (Firing Rate, ISI Histogram, Correlogram): their one table (per unit, or per bin / lag),
the histograms they attach for their window, and the block window itself (offscreen GUI)."""
import os
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import numpy as np
from PySide6.QtWidgets import QApplication

from nims.analysis.spike.correlogram import correlogram
from nims.analysis.spike.spike_train import centred_correlogram, count_within, isi_counts, smooth_rate
from nims.core import load_plugins
from nims.core.registry import PROCESSORS
from nims.data import ClusterData, DataObject, SpikeData, TableData
from nims.processing.spike._train_units import UnitPlot, plot_of

from spike_fixtures import cluster, detect, pump, spiky_signal

APP = QApplication.instance() or QApplication([])
load_plugins()
FS = 20000.0
BLOCKS = ("Firing Rate", "ISI Histogram", "Correlogram")


def run(name, inputs, **params):
    """The block's one output: its table."""
    spec = PROCESSORS[name]
    out = spec.run(spec.params_cls(**params), inputs)
    assert list(out) == ["table"], list(out)
    return out["table"]


def expect_error(fn, *fragments):
    try:
        fn()
    except ValueError as e:
        for f in fragments:
            assert f in str(e), (f, str(e))
        return
    raise AssertionError("ValueError expected")


def spikes(trains: dict, duration=None, cls=SpikeData, **kw):
    """SpikeData from {channel: times (s)} (peaks rounded to samples)."""
    t = np.concatenate([np.asarray(v, float) for v in trains.values()])
    ch = np.concatenate([np.full(len(v), c) for c, v in trains.items()])
    order = np.argsort(t, kind="stable")
    det = {"duration_s": duration} if duration else {}
    return cls(fs=FS, channels=sorted(trains), spike_channel=ch[order],
               peak_index=np.round(t[order] * FS).astype(np.int64), waveforms=np.zeros((len(t), 4), np.float32),
               detection=det, **kw)


def regular(rate, start, end, offset=0.005):
    return offset + start + np.arange(int(round((end - start) * rate))) / rate


# --- Firing Rate ------------------------------------------------------------------------------------
def test_firing_rate_numbers():
    sp = spikes({1: regular(100, 0, 10), 2: regular(20, 0, 5)}, duration=10.0)
    t = run("Firing Rate", {"spikes": sp}, bin_s=1.0)
    sm, h = t.df, plot_of(t)
    # default: one row per unit
    assert isinstance(t, TableData) and list(sm.unit) == ["1", "2"]
    assert list(sm.columns) == ["unit", "channel", "spikes", "duration_s", "mean_rate_hz", "peak_rate_hz",
                                "sd_rate_hz", "cv_rate", "active_bins"]
    assert np.allclose(sm.mean_rate_hz, [100, 10]) and np.allclose(sm.peak_rate_hz, [100, 20])
    assert list(sm.active_bins) == [10, 5] and np.isclose(sm.cv_rate[0], 0.0) and list(sm.spikes) == [1000, 100]
    # what the window draws comes with the table
    assert isinstance(h, UnitPlot) and h.measure == "rate" and h.items == ["1", "2"]
    assert np.allclose(h.edges, np.arange(11)) and h.values.shape == (2, 10)
    assert np.allclose(h.values[0], 100.0) and np.allclose(h.values[1], [20] * 5 + [0] * 5)
    assert "1000 spikes" in h.texts[0] and "100 Hz" in h.texts[0]
    # per bin: the long table
    df = run("Firing Rate", {"spikes": sp}, bin_s=1.0, rows="per bin").df
    assert list(df.columns) == ["unit", "channel", "bin_start", "bin_end", "count", "rate_hz"]
    assert len(df) == 20 and df[df.unit == "1"]["count"].sum() == 1000
    assert np.allclose(df[df.unit == "1"].rate_hz, 100.0)
    # a last, shorter bin still gives the right rate
    h = plot_of(run("Firing Rate", {"spikes": sp}, bin_s=0.3, units="1"))
    assert np.isclose(h.edges[-1], 10.0) and np.allclose(h.values[0], 100.0)
    # smoothing of a constant rate keeps it (the edges are normalised), a step gets smooth
    t = run("Firing Rate", {"spikes": sp}, bin_s=0.5, smoothing="Gaussian", smooth_s=1.0, rows="per bin")
    h = plot_of(t)
    assert h.has_smooth and np.allclose(h.smooth[0], 100.0)
    s2 = h.smooth[1]
    assert 0 < s2[10] < 20 and np.isclose(s2[0], 20, atol=0.5) and np.isclose(s2[-1], 0, atol=0.5)
    assert "rate_smooth_hz" in t.df.columns
    assert np.allclose(smooth_rate(np.r_[0, 0, 3, 0, 0.], 1.0, "moving average", 3.0), [0, 1, 1, 1, 0])
    # part of the recording; bad interval: only the good time counts, all-bad bins have no rate
    h = plot_of(run("Firing Rate", {"spikes": sp}, part=True, start=2.0, end=4.0, units="1"))
    assert np.allclose(h.edges, [2, 3, 4]) and np.allclose(h.values[0], 100)
    sp.bad_intervals = [[2.0, 2.5], [5.0, 6.0]]
    t = run("Firing Rate", {"spikes": sp}, bin_s=1.0, units="1")
    v = plot_of(t).values[0]
    assert np.allclose(v[[0, 1, 2, 3, 4, 6]], 100) and np.isnan(v[5])
    assert np.isclose(t.df.duration_s[0], 8.5) and np.isclose(t.df.mean_rate_hz[0], 100)
    assert np.isnan(run("Firing Rate", {"spikes": sp}, bin_s=1.0, units="1", rows="per bin").df.rate_hz[5])
    t = run("Firing Rate", {"spikes": sp}, bin_s=1.0, units="1", reject_bad=False)
    assert np.allclose(plot_of(t).values[0], 100)
    expect_error(lambda: run("Firing Rate", {"spikes": sp}, units="9"), "Firing Rate:", "unknown unit", "1, 2")
    expect_error(lambda: run("Firing Rate", {"spikes": sp}, part=True, start=3, end=1), "must be after")
    expect_error(lambda: run("Firing Rate", {"spikes": None}), "connect spikes")


# --- ISI Histogram ----------------------------------------------------------------------------------
def test_isi_numbers():
    t = regular(100, 0, 2)                                  # 200 spikes, ISIs of 10 ms
    extra = t[[10, 50, 90]] + 0.001                         # 3 spikes 1 ms after others: 3 violations
    sp = spikes({3: np.sort(np.r_[t, extra])}, duration=2.0)
    tab = run("ISI Histogram", {"spikes": sp}, bin_ms=1.0, max_ms=20.0, refractory_ms=1.5)
    r, h = tab.df.iloc[0], plot_of(tab)
    assert len(tab.df) == 1 and r.unit == "3"
    assert r.spikes == 203 and r.intervals == 202 and r.violations == 3
    assert np.isclose(r.violation_pct, 300 / 202) and np.isclose(r.median_isi_ms, 10.0)
    assert np.isclose(r.mode_isi_ms, 10.5) and np.isclose(r.burst_pct, 600 / 202)
    assert h.measure == "isi" and np.allclose(h.edges, np.arange(21)) and h.band == (0.0, 1.5)
    assert "3 under 1.5 ms" in h.texts[0] and not h.zero_line
    df = run("ISI Histogram", {"spikes": sp}, bin_ms=1.0, max_ms=20.0, rows="per bin").df
    assert list(df.columns) == ["unit", "channel", "bin_start_ms", "bin_end_ms", "count", "fraction"]
    c = dict(zip(df.bin_start_ms, df["count"]))
    assert c[10.0] == 199 - 3 and c[1.0] == 3 and c[9.0] == 3 and df["count"].sum() == 202
    assert np.isclose(df.fraction.sum(), 1.0)
    # ISIs rounded: exact 10 ms intervals never fall into the 9 ms bin
    edges, counts, isi = isi_counts(np.arange(1000) * 0.01 + 0.3, 1.0, 20.0)
    assert counts[10] == 999 and counts.sum() == 999
    # an ISI that spans a bad interval is dropped
    sp.bad_intervals = [[1.0, 1.0001]]
    assert run("ISI Histogram", {"spikes": sp}, bin_ms=1.0).df.intervals[0] == 201
    assert plot_of(run("ISI Histogram", {"spikes": sp}, refractory_ms=0.0)).band is None


# --- Correlogram ------------------------------------------------------------------------------------
def test_correlogram_numbers():
    a = regular(100, 0, 2)                    # 200 spikes
    b = a + 0.003                             # unit 2 fires 3 ms after unit 1
    sp = spikes({1: a, 2: b}, duration=2.1)
    tab = run("Correlogram", {"spikes": sp}, bin_ms=1.0, window_ms=50.0)
    sm, h = tab.df, plot_of(tab)
    assert h.measure == "acg" and h.items == ["1", "2"] and h.values.shape == (2, 101) and h.zero_line
    centres = h.centres()
    assert np.isclose(centres[50], 0.0) and np.isclose(h.edges[0], -50.5) and h.band == (-1.5, 1.5)
    acg = dict(zip(np.round(centres, 6), h.values[0]))
    assert acg[10.0] == 199 and acg[-10.0] == 199 and acg[20.0] == 198 and acg[0.0] == 0 and acg[5.0] == 0
    assert h.values[0].sum() == 2 * sum(200 - k for k in range(1, 6))   # lags of 10..50 ms both ways
    # same counts as the curation's correlogram with the centred window
    _, ref = correlogram(sp.peak_times[sp.spike_channel == 1], bin_ms=1.0, window_ms=50.5)
    assert np.array_equal(ref, h.values[0])
    assert list(sm.columns) == ["unit", "channel", "spikes", "close_pairs", "close_pct", "lags_in_window",
                                "peak_lag_ms"]
    assert list(sm.close_pairs) == [0, 0] and np.isclose(sm.peak_lag_ms[0], -10.0)
    df = run("Correlogram", {"spikes": sp}, bin_ms=1.0, window_ms=50.0, rows="per lag bin").df
    assert list(df.columns) == ["unit", "channel", "lag_start_ms", "lag_end_ms", "lag_ms", "count"]
    assert len(df) == 202 and df[df.unit == "1"]["count"].sum() == h.values[0].sum()
    # cross: every pair of the chosen units by default; peak at +3 ms (B after A)
    tab = run("Correlogram", {"spikes": sp}, kind="Cross (unit pairs)", bin_ms=1.0, window_ms=5.0,
              refractory_ms=4.0)
    sm, h = tab.df, plot_of(tab)
    assert h.measure == "ccg" and h.items == ["1 × 2"] and len(h.centres()) == 11
    cc = dict(zip(np.round(h.centres(), 6), h.values[0]))
    assert cc[3.0] == 200 and sum(h.values[0]) == 200
    assert sm.close_pairs[0] == 200 and np.isclose(sm.close_pct[0], 100.0) and np.isclose(sm.peak_lag_ms[0], 3.0)
    assert list(sm.columns[:7]) == ["pair", "unit_a", "unit_b", "channel_a", "channel_b", "spikes_a", "spikes_b"]
    # picked pair, reversed: peak at -3 ms; rate scale = counts / (reference spikes × bin)
    tab = run("Correlogram", {"spikes": sp}, kind="Cross (unit pairs)", pairs="2 × 1", bin_ms=1.0, window_ms=5.0,
              scale="rate (Hz)", rows="per lag bin")
    h = plot_of(tab)
    cc = dict(zip(np.round(h.centres(), 6), h.values[0]))
    assert np.isclose(cc[-3.0], 200 / (200 * 0.001)) and h.y_units == "Hz"
    assert list(tab.df.columns[:5]) == ["pair", "unit_a", "unit_b", "channel_a", "channel_b"]
    assert np.isclose(tab.df.rate_hz.max(), 1000.0) and len(tab.df) == 11
    # helpers
    e, c = centred_correlogram([0.0, 0.010], [0.0], bin_ms=10.0, window_ms=20.0)
    assert np.allclose(e, [-25, -15, -5, 5, 15, 25]) and list(c) == [0, 1, 1, 0, 0]
    assert count_within([0.0, 0.001, 0.010], None, 2.0) == 2 and count_within([0.0], [0.0015, 0.003], 2.0) == 1
    expect_error(lambda: run("Correlogram", {"spikes": sp}, kind="Cross (unit pairs)", units="1"), "two units")
    expect_error(lambda: run("Correlogram", {"spikes": sp}, kind="Cross (unit pairs)", pairs="1 × 7"),
                 "unknown pair")


# --- sorted units, labels, pickers, saving ----------------------------------------------------------
def test_sorted_units_labels_and_pickers():
    from nims.processing.spike._train_units import pair_options
    c = cluster(detect(spiky_signal(seed=21), mode="Both", high=40, low=-40), n_clusters=2)
    assert isinstance(c, ClusterData)
    names = [f"{ch}/{k}" for ch in c.channels for k in c.cluster_ids(ch)]
    for m in c.metrics:
        if m["channel"] == c.channels[0] and m["label"] == 0:
            m["group"] = "good"
    first = names[0]
    long_rows = {"Firing Rate": "per bin", "ISI Histogram": "per bin", "Correlogram": "per lag bin"}
    for block in BLOCKS:
        tab = run(block, {"spikes": c})
        assert plot_of(tab).items == names, (block, plot_of(tab).items)
        assert list(tab.df.unit) == names
        assert plot_of(tab).labels[0] == "good" and "(good)" in plot_of(tab).texts[0]
        for t in (tab, run(block, {"spikes": c}, rows=long_rows[block])):
            df = t.df
            assert {"cluster", "unit_label"} <= set(df.columns), block
            assert set(df[df.unit == first].unit_label) == {"good"}
            assert set(df[df.unit != first].unit_label) == {"unsorted"}
        pooled = run(block, {"spikes": c}, unit_mode="per channel")
        assert plot_of(pooled).items == [str(ch) for ch in c.channels]
        assert "unit_label" not in pooled.df.columns
        one = run(block, {"spikes": c}, units=names[1])
        assert plot_of(one).items == [names[1]] and list(one.df.unit) == [names[1]]
    tab = run("Correlogram", {"spikes": c}, kind="Cross (unit pairs)", units=f"{c.channels[0]}")
    assert plot_of(tab).items == [f"{names[0]} × {names[1]}"]
    assert {"cluster_a", "unit_label_a", "unit_label_b"} <= set(tab.df.columns)
    assert "(good × unsorted)" in plot_of(tab).texts[0]
    # editor pick lists come from the input
    spec = PROCESSORS["Correlogram"]
    p = spec.params_cls(units=str(c.channels[0]))
    assert [v for v, _ in pair_options({"spikes": c}, p)] == [f"{names[0]} × {names[1]}"]
    from nims.core.params import describe
    fields = {f.name: f for f in describe(spec.params_cls)}
    assert [v for v, _ in fields["units"].pick.choices({"spikes": c}, p)] == names
    assert not fields["pairs"].shown(p) and fields["pairs"].shown(spec.params_cls(kind="Cross (unit pairs)"))
    for name in BLOCKS:
        s = PROCESSORS[name]
        assert s.category == "Spike" and s.window == name and list(s.outputs) == ["table"]
    # the table saves like any table (the plot is only kept in memory, for the window)
    t = run("Firing Rate", {"spikes": c}, smoothing="Gaussian", smooth_s=0.5, bin_s=0.1)
    with tempfile.TemporaryDirectory() as tmp:
        f = os.path.join(tmp, "t.npz")
        t.save(f)
        back = DataObject.load(f)
    assert isinstance(back, TableData) and list(back.df.unit) == names and plot_of(back) is None
    assert back.df.unit_label[0] == "good"


# --- block window -----------------------------------------------------------------------------------
def _window(w, block, data, **params):
    from PySide6.QtCore import QPointF
    from nims.graph import model as M
    d = w.graph.add_node(M.DataNode())
    d.data = data
    node = w.add_processor(block, QPointF(250, 0))
    if params:
        node.set_params(PROCESSORS[block].params_cls(**params))
    w.graph.connect(d, "out", node, "spikes")
    w.on_double_click(node)
    return node, w._viewer_windows[node.id]


def _close(w, wins):
    for x in wins:
        x.close()
    w.dirty = False
    w.live.wait(5000)
    w.close()
    APP.processEvents()


def test_firing_rate_window_draws_each_unit_and_follows_settings():
    from nims.gui.figures import find_plots, save_figure
    from nims.gui.main_window import MainWindow
    w = MainWindow()
    w.resize(1200, 800)
    w.show()
    win = None
    try:
        sp = spikes({1: regular(100, 0, 10), 2: regular(20, 0, 5)}, duration=10.0)
        node, win = _window(w, "Firing Rate", sp, bin_s=1.0, smoothing="moving average", smooth_s=2.0)
        assert type(win).__name__ == "SpikeTrainWindow"
        assert pump(APP, lambda: win.data is not None), win._status.text()
        # settings on the left, the plot on the right
        assert {"bin_s", "units", "rows"} <= set(win.controls) and win.export_button.isVisible()
        assert win.unit_combo.count() == 2 and win.unit_label.text() == "Unit"
        assert "1000 spikes" in win.info.text() and "100 Hz" in win.info.text()
        assert len(win.items) == 2                                    # bars + smoothed line
        assert np.allclose(win.items[0].yData, 100.0) and len(win.items[0].xData) == 11
        win.unit_combo.setCurrentIndex(1)
        assert "100 spikes" in win.info.text() and np.allclose(win.items[0].yData[:5], 20)
        # a setting changed in the window: the block recomputes and the plot follows; the unit stays picked
        win.controls["bin_s"].setValue(0.5)
        win.controls["bin_s"].editingFinished.emit()
        assert node.params.bin_s == 0.5
        assert pump(APP, lambda: len(win.items) and len(win.items[0].xData) == 21), win._status.text()
        assert win.unit_combo.currentText() == "2"
        # the table rows choice changes the output, not the picture
        win.set_field("rows", "per bin")
        assert pump(APP, lambda: (win.last_outputs or {}).get("table") is not None
                    and len(win.last_outputs["table"].df) == 40)
        assert len(win.items[0].xData) == 21
        # every unit side by side
        win.view_combo.setCurrentIndex(1)
        assert win.is_grid() and len(win.grid_plots) == 2 and not win.unit_combo.isEnabled()
        assert len(find_plots(win)) == 2
        win.view_combo.setCurrentIndex(0)
        # figure export finds the plot
        plots = find_plots(win)
        assert len(plots) == 1 and plots[0][1] is win.plot.getPlotItem()
        with tempfile.TemporaryDirectory() as tmp:
            path = save_figure(win, os.path.join(tmp, "rate.png"))
            assert os.path.getsize(path) > 0
        # an error is shown instead of the plot
        win.set_field("units", "9")
        assert pump(APP, lambda: win.data is None), win._status.text()
        assert "unknown unit" in win.info.text() and not win.items
    finally:
        _close(w, [win] if win else [])


def test_isi_window_shows_refractory_band():
    from nims.gui.main_window import MainWindow
    w = MainWindow()
    w.show()
    win = None
    try:
        sp = spikes({1: regular(100, 0, 2), 2: regular(50, 0, 2)}, duration=2.0)
        node, win = _window(w, "ISI Histogram", sp, max_ms=30.0)
        assert type(win).__name__ == "SpikeTrainWindow"
        assert pump(APP, lambda: win.data is not None), win._status.text()
        assert len(win.items) == 2 and "intervals" in win.info.text()     # bars, refractory band
        assert win.plot.getPlotItem().getAxis("bottom").labelText == "Interval"
        win.set_field("refractory_ms", 0.0)
        assert pump(APP, lambda: len(win.items) == 1), win._status.text()  # no band
    finally:
        _close(w, [win] if win else [])


def test_correlogram_window_units_and_pairs():
    from PySide6.QtCore import Qt
    from nims.gui.main_window import MainWindow
    w = MainWindow()
    w.resize(1200, 800)
    w.show()
    win = None
    try:
        t = np.array([1.01, 1.02, 2.01, 2.02, 3.01, 3.02, 5.0])
        cl = ClusterData(fs=FS, channels=[4, 7], spike_channel=np.array([4, 4, 4, 4, 4, 7, 7]),
                         peak_index=np.round(t * FS).astype(np.int64), waveforms=np.zeros((7, 4)),
                         labels=np.array([0, 1, 0, 1, 0, 0, 0]))
        cg, win = _window(w, "Correlogram", cl)
        assert type(win).__name__ == "SpikeTrainWindow"
        assert pump(APP, lambda: win.controls["units"].list.count() == 3)
        units = win.controls["units"]
        assert [units.list.item(i).data(Qt.UserRole) for i in range(3)] == ["4/0", "4/1", "7/0"]
        assert not win.row_visible("pairs")
        assert pump(APP, lambda: win.data is not None and win.unit_combo.count() == 3), win._status.text()
        assert len(win.items) == 3                                       # bars, refractory band, zero line
        win.controls["kind"].setCurrentText("Cross (unit pairs)")
        assert cg.params.kind == "Cross (unit pairs)" and win.row_visible("pairs")
        pairs = win.controls["pairs"]
        assert pump(APP, lambda: pairs.list.count() == 3)
        assert [pairs.list.item(i).data(Qt.UserRole) for i in range(3)] == ["4/0 × 4/1", "4/0 × 7/0", "4/1 × 7/0"]
        assert pump(APP, lambda: win.unit_label.text() == "Pair" and win.unit_combo.count() == 3)
        pairs.tick(["4/1 × 7/0"])
        assert cg.params.pairs == "4/1 × 7/0"
        assert pump(APP, lambda: [win.unit_combo.itemText(i) for i in range(win.unit_combo.count())]
                    == ["4/1 × 7/0"]), win._status.text()
        assert "4/1 × 7/0" in win.plot.getPlotItem().titleLabel.text
    finally:
        _close(w, [win] if win else [])
