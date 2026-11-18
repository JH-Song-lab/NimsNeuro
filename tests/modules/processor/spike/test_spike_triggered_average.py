"""Spike-triggered average block: a known waveform added to the signal at every spike comes back, different
sampling rates of spikes and signal, spikes off the edges / on bad intervals skipped, units per cluster with
their curation label, channel modes, the random spike limit, chunked averaging, the one table (per unit ×
channel, or per sample) and the block window (offscreen GUI)."""
import os
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import numpy as np
from PySide6.QtWidgets import QApplication

from nims.modlib.internal.spike.triggered_average import triggered_average, usable_windows
from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.warnings import collect
from nims.framework.datatype import ClusterData, DataObject, SignalData, SpikeData, TableData
from nims.modlib.internal.spike.train_units import plot_of
from nims.modules.processor.spike.spike_triggered_average import StaPlot

APP = QApplication.instance() or QApplication([])
load_plugins()
BLOCK = "Spike-triggered average"

FS_SIG = 1000.0     # e.g. an LFP
FS_SPK = 30000.0    # spikes detected on the wide-band recording
T0 = 0.5            # the recording does not start at 0


def run(name, inputs, **params):
    """The block's one output, its table (with the averages attached for the window: plot_of)."""
    spec = PROCESSORS[name]
    out = spec.run(spec.params_cls(**params), inputs)
    assert list(out) == ["table"], list(out)
    return out["table"]


def sta_of(inputs, **params):
    sta = plot_of(run(BLOCK, inputs, **params))
    assert isinstance(sta, StaPlot)
    return sta


def expect_error(fn, *fragments):
    try:
        fn()
    except ValueError as e:
        for f in fragments:
            assert f in str(e), (f, str(e))
        return
    raise AssertionError("ValueError expected")


def bump(amp, at_ms, width_ms=3.0, before=0.05, after=0.05, fs=FS_SIG):
    """Waveform on the STA time axis (n_pre = before·fs samples before the spike)."""
    t = (np.arange(int(round((before + after) * fs))) - int(round(before * fs))) / fs
    return amp * np.exp(-0.5 * ((t - at_ms / 1000) / (width_ms / 1000)) ** 2)


def recording(spike_times, shapes, n_ch=3, seconds=20.0, noise=0.0, seed=0, before=0.05):
    """Signal (FS_SIG, starting at T0) with shapes[ch] added around every spike time (window start =
    nearest signal sample of the spike − before)."""
    rng = np.random.default_rng(seed)
    n = int(seconds * FS_SIG)
    data = rng.normal(0, noise, (n_ch, n)) if noise else np.zeros((n_ch, n))
    n_pre = int(round(before * FS_SIG))
    for t in spike_times:
        s = int(round((t - T0) * FS_SIG)) - n_pre
        for ch, w in shapes.items():
            a, b = max(s, 0), min(s + len(w), n)
            if b > a:
                data[ch, a:b] += w[a - s:b - s]
    return SignalData(data=data.astype(np.float32), fs=FS_SIG, t0=T0, channels=list(range(1, n_ch + 1)))


def spikes_at(times, channel=2, cls=SpikeData, **kw):
    times = np.asarray(times)
    return cls(fs=FS_SPK, t0=T0, channels=[1, 2, 3], spike_channel=np.full(len(times), channel),
               peak_index=np.round((times - T0) * FS_SPK).astype(np.int64), waveforms=np.zeros((len(times), 4)),
               **kw)


def spike_times(n=110, seed=1, lo=1.0, spacing=0.15):
    """n times from lo (s), `spacing` apart plus a random jitter (not on the signal's sample grid). The
    spacing keeps the windows of one train apart, so each average holds only its own waveform. Times are on
    the spikes' 30 kHz grid (what peak_index can hold), so the signal gets the waveform where the block
    looks for it."""
    t = lo + np.arange(n) * spacing + np.random.default_rng(seed).uniform(0, 0.03, n)
    return T0 + np.round((t - T0) * FS_SPK) / FS_SPK


# --- the average itself ---------------------------------------------------------------------------
def test_recovers_known_waveform_with_different_fs():
    t = spike_times()
    w = bump(10.0, 5.0)
    sig = recording(t, {1: w})          # channel 2 (row 1) carries the waveform
    table = run(BLOCK, {"spikes": spikes_at(t), "signal": sig})
    sta = plot_of(table)
    assert isinstance(table, TableData) and isinstance(sta, StaPlot)
    assert sta.units == ["2"] and sta.channels == [1, 2, 3] and sta.channel_labels == ["1", "2", "3"]
    assert sta.mean.shape == (1, 3, len(w)) and np.isclose(sta.t[0], -0.05)
    assert np.allclose(np.diff(sta.t), 1 / FS_SIG)       # the signal's clock, not the spikes' 30 kHz
    assert sta.n_spikes == [len(t)]
    assert np.allclose(sta.mean[0, 1], w, atol=1e-4)
    assert np.allclose(sta.mean[0, [0, 2]], 0, atol=1e-6)
    assert np.allclose(sta.sem[0], 0, atol=1e-4)  # every spike carries the same waveform
    k = int(np.argmax(w))
    assert np.isclose(sta.t[k], 0.005)
    df = table.df
    assert list(df.columns) == ["unit", "channel", "signal_channel", "n_spikes", "peak", "peak_latency_s"]
    row = df[df["signal_channel"] == 2].iloc[0]
    assert row["n_spikes"] == len(t) and np.isclose(row["peak"], 10.0, atol=1e-3)
    assert np.isclose(row["peak_latency_s"], 0.005)
    assert np.allclose(sta.peaks[(0, 1)], (row["peak"], row["peak_latency_s"]))
    # per sample: the mean ± SEM waveform, one row per sample of each unit × channel
    df = run(BLOCK, {"spikes": spikes_at(t), "signal": sig}, rows="per sample (mean ± SEM)").df
    assert list(df.columns) == ["unit", "channel", "signal_channel", "n_spikes", "time_s", "mean", "sem"]
    assert len(df) == 3 * len(w)
    ch2 = df[df.signal_channel == 2]
    assert np.allclose(ch2["mean"], w, atol=1e-4) and np.allclose(ch2.time_s, sta.t)
    assert np.allclose(ch2["sem"], 0, atol=1e-4) and set(ch2.n_spikes) == {len(t)}


def test_noise_gives_the_expected_sem():
    t = spike_times(n=120, seed=2)
    sig = recording(t, {0: bump(-6.0, -2.0)}, noise=4.0, seed=5)
    sta = sta_of({"spikes": spikes_at(t), "signal": sig})
    assert np.isclose(np.nanmean(sta.sem[0, 2]), 4.0 / np.sqrt(120), rtol=0.15)  # σ / √n
    assert np.allclose(sta.mean[0, 0], bump(-6.0, -2.0), atol=1.5)
    tab = run(BLOCK, {"spikes": spikes_at(t), "signal": sig}, channel_mode="chosen", channels="1",
              polarity="min").df
    assert len(tab) == 1 and np.isclose(tab["peak"][0], -6.0, atol=1.0)
    assert np.isclose(tab["peak_latency_s"][0], -0.002, atol=0.002)


def test_chunked_average_matches_numpy():
    rng = np.random.default_rng(3)
    data = (rng.normal(1000.0, 2.0, (4, 5000))).astype(np.float32)  # large offset: stable variance needed
    starts = rng.integers(0, 4900, 777)
    windows = np.stack([data[[0, 2, 3], s:s + 60] for s in starts]).astype(np.float64)
    for chunk in (60, 1000, 10 ** 9):
        mean, sem = triggered_average(data, [0, 2, 3], starts, 60, chunk_elements=chunk)
        assert np.allclose(mean, windows.mean(axis=0), atol=1e-9)
        assert np.allclose(sem, windows.std(axis=0, ddof=1) / np.sqrt(len(starts)), rtol=1e-7)
    mean, sem = triggered_average(data, [1], starts[:1], 60)
    assert np.allclose(mean[0], data[1, starts[0]:starts[0] + 60]) and np.isnan(sem).all()


def test_edges_and_bad_intervals_are_skipped():
    t = np.array([T0 + 0.01, 2.0, 5.5, 8.0, T0 + 19.99])  # first / last run off the signal
    sig = recording(t, {1: bump(10.0, 0.0)})
    sig.bad_intervals = [[5.45, 5.52]]                      # overlaps the window of the spike at 5.5 s
    with collect() as w:
        sta = sta_of({"spikes": spikes_at(t), "signal": sig})
    assert sta.n_spikes == [2]
    assert any("start / end" in m and "2 spike" in m for m in w.messages)
    assert any("bad interval" in m and "1 spike" in m for m in w.messages)
    assert np.allclose(sta.mean[0, 1], bump(10.0, 0.0), atol=1e-4)
    assert sta_of({"spikes": spikes_at(t), "signal": sig}, reject_bad=False).n_spikes == [3]
    keep, n_edge, n_bad = usable_windows(np.array([-1, 0, 95, 96]), 5, 100, 0.0, 1.0, [[50, 60]])
    assert list(keep) == [False, True, True, False] and (n_edge, n_bad) == (2, 0)
    expect_error(lambda: run(BLOCK, {"spikes": spikes_at(t + 100), "signal": sig}), "outside the signal")
    expect_error(lambda: run(BLOCK, {"spikes": spikes_at(t), "signal": sig}, before=0, after=0),
                 "shorter than one sample")
    expect_error(lambda: run(BLOCK, {"spikes": spikes_at(t), "signal": None}), "connect a continuous signal")
    expect_error(lambda: run(BLOCK, {"spikes": None, "signal": sig}), "connect spikes")


# --- units, channels, options ------------------------------------------------------------------------
def clustered():
    """Channel 2: cluster 0 → +8 bump on signal channel 2; cluster 1 → −5 bump on channel 3. Channel 1:
    one cluster with a +3 bump on signal channel 1. Two unclustered spikes."""
    t0s, t1s, t2s = spike_times(60, seed=4), spike_times(50, seed=5), spike_times(40, seed=6)
    w0, w1, w2 = bump(8.0, 2.0), bump(-5.0, 10.0), bump(3.0, -4.0)
    data = (recording(t0s, {1: w0}).data + recording(t1s, {2: w1}).data + recording(t2s, {0: w2}).data)
    sig = SignalData(data=data, fs=FS_SIG, t0=T0, channels=[1, 2, 3])
    junk = np.array([3.3, 7.7])
    times = np.concatenate([t0s, t1s, t2s, junk])
    order = np.argsort(times)
    ch = np.concatenate([np.full(110, 2), np.full(40, 1), np.full(2, 2)])[order]
    lab = np.concatenate([np.zeros(60), np.ones(50), np.zeros(40), [-1, -1]]).astype(int)[order]
    metrics = [{"channel": 2, "label": 0, "group": "good"}, {"channel": 2, "label": 1, "group": "mua"},
               {"channel": 1, "label": 0}]
    cl = ClusterData(fs=FS_SPK, t0=T0, channels=[1, 2, 3], spike_channel=ch,
                     peak_index=np.round((times[order] - T0) * FS_SPK).astype(np.int64),
                     waveforms=np.zeros((len(times), 4)), labels=lab, metrics=metrics)
    return cl, sig, (w0, w1, w2)


def test_per_cluster_units_with_labels():
    cl, sig, (w0, w1, w2) = clustered()
    table = run(BLOCK, {"spikes": cl, "signal": sig})
    sta, df = plot_of(table), table.df
    assert sta.units == ["1/0", "2/0", "2/1"] and sta.n_spikes == [40, 60, 50]
    assert sta.labels == ["unsorted", "good", "mua"]
    assert np.allclose(sta.mean[1, 1], w0, atol=1e-4) and np.allclose(sta.mean[2, 2], w1, atol=1e-4)
    assert np.allclose(sta.mean[0, 0], w2, atol=1e-4)
    assert list(df.columns) == ["unit", "channel", "cluster", "unit_label", "signal_channel", "n_spikes", "peak",
                                "peak_latency_s"]
    assert len(df) == 9
    good = df[(df["unit"] == "2/0") & (df["signal_channel"] == 2)].iloc[0]
    assert good["unit_label"] == "good" and good["cluster"] == 0 and good["n_spikes"] == 60
    assert np.isclose(good["peak"], 8.0, atol=1e-3)
    mua = df[(df["unit"] == "2/1") & (df["signal_channel"] == 3)].iloc[0]
    assert np.isclose(mua["peak"], -5.0, atol=1e-3) and np.isclose(mua["peak_latency_s"], 0.010)
    long = run(BLOCK, {"spikes": cl, "signal": sig}, rows="per sample (mean ± SEM)").df
    assert {"cluster", "unit_label"} <= set(long.columns) and len(long) == 9 * 100
    assert set(long[long.unit == "2/1"].unit_label) == {"mua"}
    # pooled per channel: the unclustered spikes count too; the label lists the clusters' labels
    table = run(BLOCK, {"spikes": cl, "signal": sig}, unit_mode="per channel")
    assert plot_of(table).units == ["1", "2"] and plot_of(table).n_spikes == [40, 112]
    assert "cluster" not in table.df.columns and plot_of(table).labels[1] == "good, mua"
    # unit selection (same naming as PSTH)
    assert sta_of({"spikes": cl, "signal": sig}, units="2/1").units == ["2/1"]
    assert sta_of({"spikes": cl, "signal": sig}, units="2").units == ["2/0", "2/1"]
    expect_error(lambda: run(BLOCK, {"spikes": cl, "signal": sig}, units="9"),
                 "Spike-triggered average: unknown unit", "2/0")


def test_channel_modes():
    cl, sig, (w0, w1, w2) = clustered()
    sig.bad_channels = [3]
    assert sta_of({"spikes": cl, "signal": sig}).channels == [1, 2]   # "all" leaves the bad channel out
    table = run(BLOCK, {"spikes": cl, "signal": sig}, channel_mode="the spike's own channel")
    sta, df = plot_of(table), table.df
    assert sta.channels == [1, 2] and len(df) == 3
    assert list(df["signal_channel"]) == list(df["channel"]) == [1, 2, 2]
    assert sta.rows_of(0) == [0] and sta.rows_of(1) == [1] and np.isnan(sta.mean[0, 1]).all()
    assert np.allclose(sta.mean[1, 1], w0, atol=1e-4)
    long = run(BLOCK, {"spikes": cl, "signal": sig}, channel_mode="the spike's own channel",
               rows="per sample (mean ± SEM)").df
    assert len(long) == 3 * 100 and np.isfinite(long["mean"]).all()   # only where a unit was averaged
    table = run(BLOCK, {"spikes": cl, "signal": sig}, channel_mode="chosen", channels="3, 1")
    assert plot_of(table).channels == [1, 3] and len(table.df) == 6
    expect_error(lambda: run(BLOCK, {"spikes": cl, "signal": sig}, channel_mode="chosen"),
                 "no signal channel chosen")
    expect_error(lambda: run(BLOCK, {"spikes": cl, "signal": sig}, channel_mode="chosen", channels="7"),
                 "no channel 7")
    other = SignalData(data=sig.data[:1], fs=FS_SIG, t0=T0, channels=[9])
    expect_error(lambda: run(BLOCK, {"spikes": cl, "signal": other}, channel_mode="the spike's own channel"),
                 "none of the spike channels")


def test_limit_baseline_and_pickers():
    cl, sig, _ = clustered()
    a = sta_of({"spikes": cl, "signal": sig}, limit=True, max_spikes=10, seed=1)
    b = sta_of({"spikes": cl, "signal": sig}, limit=True, max_spikes=10, seed=1)
    c = sta_of({"spikes": cl, "signal": sig}, limit=True, max_spikes=10, seed=2)
    assert a.n_spikes == [10, 10, 10]
    assert np.array_equal(a.mean, b.mean, equal_nan=True)
    assert not np.array_equal(a.mean, c.mean, equal_nan=True)
    # a unit subset does not depend on which other units are averaged
    d = sta_of({"spikes": cl, "signal": sig}, limit=True, max_spikes=10, seed=1, units="2/1")
    assert np.array_equal(d.mean[0], a.mean[2], equal_nan=True)
    offset = SignalData(data=sig.data + 100, fs=FS_SIG, t0=T0, channels=[1, 2, 3])
    sta = sta_of({"spikes": cl, "signal": offset}, baseline="mean before the spike")
    assert np.allclose(sta.mean[:, :, :50].mean(axis=2), 0, atol=1e-3)
    # pickers in the block window: units and signal channels of the inputs
    spec = PROCESSORS[BLOCK]
    p = spec.params_cls()
    fields = {f.name: f for f in spec.params_cls.__dataclass_fields__.values()}
    units = fields["units"].metadata["pick"].choices({"spikes": cl, "signal": sig}, p)
    assert [u for u, _ in units] == ["1/0", "2/0", "2/1"]
    chans = fields["channels"].metadata["pick"].choices({"spikes": cl, "signal": sig}, p)
    assert [c for c, _ in chans] == ["1", "2", "3"]
    assert spec.category == "Spike" and spec.window == BLOCK and list(spec.outputs) == ["table"]


def test_detected_and_clustered_spikes_run():
    from helpers.spike import cluster, detect, spiky_signal
    x = spiky_signal(n_ch=2)
    cl = cluster(detect(x, mode="Both", high=40, low=-40), n_clusters=2)
    table = run(BLOCK, {"spikes": cl, "signal": x}, before=0.001, after=0.001,
                channel_mode="the spike's own channel")
    sta = plot_of(table)
    assert sta.n_units >= 2 and sta.mean.shape[2] == 40 and np.isclose(sta.t[1] - sta.t[0], 1 / x.fs)
    assert sum(sta.n_spikes) > 0 and len(table.df) == sta.n_units


def test_table_saves_like_any_table():
    cl, sig, _ = clustered()
    table = run(BLOCK, {"spikes": cl, "signal": sig}, channel_mode="the spike's own channel",
                rows="per sample (mean ± SEM)")
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "sta.npz")
        table.save(f)
        back = DataObject.load(f)
    assert isinstance(back, TableData) and back.columns == table.columns and len(back.df) == len(table.df)
    assert np.allclose(back.df["mean"], table.df["mean"]) and plot_of(back) is None


# --- block window -----------------------------------------------------------------------------------
def test_block_window_draws_units_compares_and_follows_settings():
    import time
    from PySide6.QtCore import QPointF, Qt
    from nims.framework.graph import model as M
    from nims.framework.gui.figures import find_plots, save_figure
    from nims.framework.gui.main_window import MainWindow

    def pump(cond, timeout=10.0):
        end = time.time() + timeout
        while time.time() < end:
            APP.processEvents()
            if cond():
                return True
            time.sleep(0.01)
        return bool(cond())

    def data_node(w, obj, y):
        node = w.graph.add_node(M.DataNode())
        node.data, node.pos = obj, (0.0, float(y))
        return node

    cl, sig, (w0, w1, w2) = clustered()
    w = MainWindow()
    w.resize(1200, 800)
    w.show()
    win = None
    try:
        s, x = data_node(w, cl, 0), data_node(w, sig, 150)
        node = w.add_processor(BLOCK, QPointF(250, 0))
        w.graph.connect(s, "out", node, "spikes")
        w.graph.connect(x, "out", node, "signal")
        w.on_double_click(node)
        win = w._viewer_windows[node.id]
        assert type(win).__name__ == "SpikeTriggeredAverageWindow"
        # the settings: unit / channel pickers from the inputs, rows that apply
        assert pump(lambda: win.controls["units"].list.count() == 3)
        units = win.controls["units"]
        assert [units.list.item(i).data(Qt.UserRole) for i in range(3)] == ["1/0", "2/0", "2/1"]
        assert not win.row_visible("channels") and not win.row_visible("max_spikes")
        # the plot: one unit on one channel, mean + SEM band
        assert pump(lambda: win.data is not None), win._status.text()
        assert win.unit_combo.count() == 3 and win.channel_combo.count() == 3
        assert "40 spikes" in win.info.text() and "unsorted" in win.info.text()
        win.unit_combo.setCurrentText("2/1")
        win.channel_combo.setCurrentIndex(2)
        assert "50 spikes" in win.info.text() and "mua" in win.info.text() and "-5" in win.info.text()
        assert len(win.items) == 4                    # band (2 edges + fill) + mean
        assert np.allclose(win.items[-1].yData, w1, atol=1e-4)
        # compare units: every unit on the channel, one line each, with a legend
        win.compare_box.setChecked(True)
        assert not win.unit_combo.isEnabled() and len(win.items) == 3
        assert len(win.legend.items) == 3 and "n=50" in win.legend.items[2][1].text
        win.compare_box.setChecked(False)
        # a setting changed in the window: the block recomputes and the plot follows
        win.controls["channel_mode"].setCurrentText("the spike's own channel")
        assert node.params.channel_mode == "the spike's own channel"
        assert pump(lambda: win.channel_combo.count() == 1), win._status.text()
        assert win.unit_combo.currentText() == "2/1" and win.channel_combo.currentText() == "2"
        win.set_field("after", 0.1)
        assert pump(lambda: len(win.items) and len(win.items[-1].xData) == 150), win._status.text()
        win.controls["channel_mode"].setCurrentText("chosen")
        assert win.row_visible("channels")
        chans = win.controls["channels"]
        assert pump(lambda: chans.list.count() == 3)
        chans.tick(["3"])
        assert node.params.channels == "3"
        assert pump(lambda: [win.channel_combo.itemText(i) for i in range(win.channel_combo.count())] == ["3"])
        win.controls["limit"].setChecked(True)
        assert win.row_visible("max_spikes") and win.row_visible("seed")
        # figure export finds the plot
        plots = find_plots(win)
        assert len(plots) == 1 and plots[0][1] is win.plot.getPlotItem()
        with tempfile.TemporaryDirectory() as tmp:
            assert os.path.getsize(save_figure(win, os.path.join(tmp, "sta.png"))) > 0
    finally:
        if win:
            win.close()
        w.dirty = False
        w.live.wait(5000)
        w.close()
        APP.processEvents()
