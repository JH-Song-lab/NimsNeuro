"""Spike Clustering block (spike sorting step 2): compute, per-channel reuse, saved clusters, live window."""
import os

import numpy as np

from nims.modlib.internal.spike.cluster import cluster_spikes
from nims.framework.core import load_plugins
from nims.framework.datatype import ClusterData
from nims.framework.datatype.annotations import annotate
from nims.framework.graph.model import DataNode, Graph, ProcessorNode
from nims.modlib.internal.spike import spike_compute

from helpers.spike import _pump, cluster, detect, spiky_signal

load_plugins()


def test_matches_cluster_spikes():
    x = spiky_signal()
    spikes = detect(x, mode="Both", high=40, low=-40)
    c = cluster(spikes, n_clusters=2)
    ref = cluster_spikes(spikes, "KMeans", 2, 2)
    same = [np.array_equal(c.labels[c.spike_channel == ch], ref.labels[ref.spike_channel == ch]) or
            np.array_equal(c.labels[c.spike_channel == ch], 1 - ref.labels[ref.spike_channel == ch])
            for ch in c.channels]
    assert all(same)          # the same partition (numbering may follow amplitude)
    assert c.history[-1]["op"] == "Spike Clustering" and c.history[-2]["op"] == "Spike Detection"
    assert all(c.cluster_ids(ch) == [0, 1] for ch in c.channels)
    # view settings (average shown, current channel) give the same result object back
    assert cluster(spikes, n_clusters=2, stat="Median ± SEM", channel="3") is c
    assert cluster(spikes, n_clusters=2, colors={"0": "#ff0000"}, wave_width=2.0, point_size=12.0) is c


def test_only_changed_channels_are_clustered_again():
    x = spiky_signal(seed=7)                       # not clustered by another test (results are remembered)
    calls = []
    real = spike_compute.cluster_job

    def counting(work):
        calls.append(len(work[0]))
        return real(work)
    spike_compute.cluster_job = counting
    try:
        a = cluster(detect(x, mode="Both", high=40, low=-40), n_clusters=2)
        assert len(calls) == 4
        calls.clear()
        # channel 1 (positive and negative spikes) detects only the negative ones now
        own = {"1": {"method": "µV", "mode": "Low", "high": 40, "low": -40}}
        b = cluster(detect(x, mode="Both", high=40, low=-40, thresholds=own), n_clusters=2)
        assert b.counts()[1] < a.counts()[1] and len(calls) == 1      # channel 1 only
        np.testing.assert_array_equal(a.labels[a.spike_channel == 2], b.labels[b.spike_channel == 2])
        calls.clear()
        own = {"2": {"method": "µV", "mode": "Low", "high": 40, "low": -40}}   # same spikes on channel 2
        cluster(detect(x, mode="Both", high=40, low=-40, thresholds=own), n_clusters=2)
        assert not calls
    finally:
        spike_compute.cluster_job = real


def test_saved_clusters_are_shown_as_saved():
    x = spiky_signal()
    c = cluster(detect(x, mode="Both", high=40, low=-40), n_clusters=2)
    calls = []
    real = spike_compute.cluster_job
    spike_compute.cluster_job = lambda w: calls.append(1) or real(w)
    try:
        again = cluster(c)                          # the saved file connected to the block
    finally:
        spike_compute.cluster_job = real
    assert not calls and isinstance(again, ClusterData)
    np.testing.assert_array_equal(again.labels, c.labels)


def test_average_and_draw_style():
    from nims.modlib.internal.spike.waveform_stats import MEDIAN_SE, average_waveform, draw_style
    w = np.random.default_rng(0).normal(size=(400, 10))
    m, se = average_waveform(w)
    np.testing.assert_allclose(m, w.mean(0))
    np.testing.assert_allclose(se, w.std(0, ddof=1) / 20)
    med, mse = average_waveform(w, "median")
    np.testing.assert_allclose(med, np.median(w, 0))
    np.testing.assert_allclose(mse, se * MEDIAN_SE)
    styles = [draw_style(n) for n in (5, 50, 500, 5000)]
    assert all(a[0] >= b[0] and a[1] >= b[1] for a, b in zip(styles, styles[1:]))   # thinner, fainter
    assert styles[-1][0] >= 5


def test_window_overview_waveforms_and_per_channel_settings():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import pyqtgraph as pg
    from PySide6.QtWidgets import QApplication
    from nims.framework.gui.main_window.window import MainWindow
    app = QApplication.instance() or QApplication([])
    mw = MainWindow()
    g: Graph = mw.graph
    d = g.add_node(DataNode())
    d.data = spiky_signal(n_ch=8, seconds=1.0)
    det = g.add_node(ProcessorNode("Spike Detection", {"method": "µV", "mode": "Both", "high": 40.0, "low": -40.0}))
    clu = g.add_node(ProcessorNode("Spike Clustering", {"n_clusters": 2}))
    g.connect(d, "out", det, "in")
    g.connect(det, "spikes", clu, "spikes")
    w = mw.open_viewer(clu)
    try:
        assert type(w).__name__ == "SpikeClusteringWindow"
        assert _pump(app, lambda: w.clusters is not None), w._status.text()
        placed = set(w.overview.picker.current().channels) & set(range(1, 9))   # layouts saved by other tests may win
        if w.overview.picker.current().origin == "auto":
            placed = set(range(1, 9))
        assert {p.channel_id for p in w.overview.plots if p.channel_id is not None} == placed
        assert "2 cl" in w.overview.plots[0].plotItem.titleLabel.text or \
            any("2 cl" in p.plotItem.titleLabel.text for p in w.overview.plots if p.channel_id is not None)
        assert sorted(w.waves.panels) == [0, 1] and w.channel == 1
        # every plot shows the whole snippet with 0 ms (the peak) in the middle, the same range in each plot
        # (pyqtgraph's view links shifted plots of other grid cells: 0 ms at the left edge)
        t = w.clusters.waveform_time() * 1000
        for plots in ([q for q in w.overview.plots if q.channel_id is not None], list(w.waves.panels.values())):
            ranges = {tuple(round(v, 9) for v in q.viewRange()[0]) for q in plots}
            (x0, x1), = ranges
            assert x0 < t[0] and x1 > t[-1] and abs((x0 + x1) / 2 - (t[0] + t[-1]) / 2) < 0.1
        # probe map plot size: fixed px (scrolls when too big) or fitted to the window; kept in the block
        w.overview.width_box.setValue(250)
        w.overview.height_box.setValue(120)
        assert (clu.params.map_width, clu.params.map_height) == (250, 120)
        assert all(q.minimumWidth() == q.maximumWidth() == 250 and q.maximumHeight() == 120 for q in w.overview.plots)
        w.overview.width_box.setValue(0)
        assert clu.params.map_width == 0 and w.overview.width_box.text() == "Fit"
        assert all(q.minimumWidth() == 60 and q.maximumWidth() > 10000 for q in w.overview.plots)
        w.overview.channelClicked.emit(3)
        assert w.channel == 3 and clu.params.channel == "3" and w.channel_box.currentText() == "3"
        w.overview.stat_box.setCurrentText("Median ± SEM")
        assert clu.params.stat == "Median ± SEM"
        # overview: zoom one plot (wheel / drag) and the others follow; the view stays on redraw; Fit undoes it
        live = [q for q in w.overview.plots if q.channel_id is not None]
        vb = live[0].plotItem.getViewBox()
        vb.setRange(yRange=(-5, 5), padding=0)
        vb.sigRangeChangedManually.emit([True, True])
        assert w.overview.zoomed and abs(live[1].viewRange()[1][0] + 5) < 1e-6
        w.overview._draw()
        assert abs(live[0].viewRange()[1][0] + 5) < 1e-6
        w.overview.fit()
        assert not w.overview.zoomed and live[1].viewRange()[1][0] < -5
        assert w.channel == 3                                    # zooming did not pick another channel
        # the probe map is a tab of its own; a double click there opens that channel in the Channel tab
        assert [w.tabs.tabText(i) for i in range(w.tabs.count())] == ["Channel", "Probe map"]
        w.tabs.setCurrentWidget(w.overview)
        assert clu.params.tab == "Probe map"
        w.overview.channelOpened.emit(4)
        assert w.channel == 4 and w.tabs.currentIndex() == 0 and clu.params.tab == "Channel"
        w.pick_channel(3)
        # channel 3 gets its own settings: 3 clusters; the others keep 2
        first = w.clusters
        w.panel.own.setChecked(True)
        w.panel.n_clusters.setValue(3)
        w.panel.run.click()
        assert clu.params.cluster_settings["3"]["n_clusters"] == 3
        assert _pump(app, lambda: w.clusters is not first and len(w.clusters.cluster_ids(3)) == 3)
        assert len(w.clusters.cluster_ids(4)) == 2 and sorted(w.waves.panels) == [0, 1, 2]
        w.panel.checks[1].setChecked(True)          # ticking a cluster highlights its waveform panel
        assert w.waves.panels[1].backgroundBrush().color().name() == "#fff8e1"

        # lines & colours: view settings of the block, drawn by every part without clustering again
        shown = w.clusters
        dlg = w.open_style()
        assert sorted(dlg.swatches) == [0, 1, 2]
        dlg.set_color(0, "#ff0000")
        dlg.set_mean_color("#00aa00")
        dlg.wave_width.setValue(2.5)
        dlg.wave_opacity.setValue(50)
        dlg.mean_width.setValue(4.0)
        dlg.overview_width.setValue(3.0)
        dlg.band_opacity.setValue(0)
        dlg.point_size.setValue(12)
        p = clu.params
        assert p.colors == {"0": "#ff0000"} and (p.wave_width, p.wave_opacity, p.mean_width) == (2.5, 50, 4.0)
        waves, mean = (i.opts["pen"] for i in w.waves.panels[0].plotItem.listDataItems())
        assert (waves.color().name(), waves.color().alpha(), waves.widthF()) == ("#ff0000", 128, 2.5), \
            (waves.color().name(), waves.color().alpha(), waves.widthF(), dict(clu.params.colors))
        assert mean.color().name() == "#00aa00" and mean.widthF() == 4.0
        assert w.waves.panels[1].plotItem.listDataItems()[0].opts["pen"].widthF() == 2.5   # every cluster
        plot = next(q for q in w.overview.plots if q.channel_id == 3)
        lines = plot.plotItem.listDataItems()
        assert len(lines) == 3 and lines[0].opts["pen"].color().name() == "#ff0000"       # no ± SEM band at 0 %
        assert lines[0].opts["pen"].widthF() == 3.0
        assert w.panel.scatter_items[0].opts["symbolSize"] == 12
        assert pg.mkBrush(w.panel.scatter_items[0].opts["symbolBrush"]).color().name() == "#ff0000"
        assert w.panel.scatter_items[1].opts["symbolSize"] == 16                        # still ticked: larger
        assert dlg.swatches[0].styleSheet().count("#ff0000") == 1
        _pump(app, lambda: False, timeout=0.5)
        assert w.clusters is shown                                                     # nothing re-clustered
        dlg.reset()
        p = clu.params
        assert p.colors == {} and p.mean_color == "" and p.wave_width == 0.0 and p.point_size == 7.0
        assert dlg.wave_width.text() == "Auto" and dlg.band_opacity.value() == 27
        # undo brings the colour back into the window and the dialog
        mw.history.coalesce_s = 0.0
        mw.flush_history()
        dlg.set_color(1, "#0000ff")
        assert "#0000ff" in dlg.swatches[1].styleSheet()
        mw.flush_history()
        mw.undo()
        assert _pump(app, lambda: "1" not in clu.params.colors and "#0000ff" not in dlg.swatches[1].styleSheet())
        pen = w.waves.panels[1].plotItem.listDataItems()[0].opts["pen"]
        assert pen.color().name() != "#0000ff"
    finally:
        w.close()
        mw.live.wait(5000)
        mw.dirty = False
        mw.close()


def test_per_channel_settings_and_chosen_channels():
    x = spiky_signal()
    s = detect(x, mode="Both", high=40, low=-40)
    c = cluster(s, n_clusters=2, cluster_all=False, cluster_channels=["1", "3"],
                cluster_settings={"3": {"algorithm": "GMM", "n_clusters": 3, "n_pcs": 3}})
    assert c.cluster_ids(1) == [0, 1] and len(c.cluster_ids(3)) == 3 and c.cluster_ids(2) == []
    assert np.all(c.labels[c.spike_channel == 2] == -1)
    assert c.clustering["per_channel"]["3"]["algorithm"] == "GMM" and c.features.shape[1] == 3


def test_one_spike_channel_does_not_crash():
    x = spiky_signal(n_ch=2, seconds=0.2)
    x.data[:] = np.random.default_rng(0).normal(0, 1, x.data.shape)
    x.data[1, 2000:2040] -= 100  # exactly one spike on channel 2
    s = detect(x, mode="Low", low=-40)
    c = cluster(s)
    assert s.counts() == {2: 1} and c.cluster_ids(2) == [] and c.metrics == []


def test_cluster_spikes_skips_annotated_spikes():
    x = spiky_signal(n_ch=2)
    s = detect(x, mode="Both", high=40, low=-40)
    t = s.peak_times
    a, b = float(t[0]) - 0.001, float(t[0]) + 0.3
    c = cluster_spikes(annotate(s, intervals=[[a, b]], channels=[2]), "KMeans", 2, 2)
    inside = (t >= a) & (t < b)
    assert inside.any() and np.all(c.labels[inside] == -1)
    assert np.all(c.labels[s.spike_channel == 2] == -1) and c.cluster_ids(1) == [0, 1]


def test_clusters_are_numbered_by_amplitude():
    from nims.modlib.internal.spike.spike_compute import by_amplitude
    lab, rows = by_amplitude(np.array([0, 1, 2, 1, -1]), [{"label": 0, "p2p": 50.0}, {"label": 1, "p2p": 200.0},
                                                          {"label": 2, "p2p": 90.0}])
    assert lab.tolist() == [2, 0, 1, 0, -1] and [(r["label"], r["p2p"]) for r in rows] == [(0, 200.0), (1, 90.0),
                                                                                            (2, 50.0)]
    c = cluster(detect(spiky_signal(seed=13), mode="Both", high=40, low=-40), n_clusters=2)
    for ch in c.channels:
        p2p = [r["p2p"] for r in sorted((r for r in c.metrics if r["channel"] == ch), key=lambda r: r["label"])]
        assert p2p == sorted(p2p, reverse=True)
        m = c.spike_channel == ch
        means = [c.waveforms[m & (c.labels == k)].mean(0) for k in (0, 1)]
        assert np.ptp(means[0]) >= np.ptp(means[1])
import os
import tempfile

import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.datatype import ClusterData, DataObject, SignalData
from nims.framework.graph.model import ProcessorNode

from helpers.analysis import ANALYSES, run_analysis  # noqa: E402

load_plugins()
FS_SPIKY = 20000.0


def run_out(name, x, **params):
    if name in ANALYSES:  # former blocks, now algorithms used by the viewers
        return run_analysis(name, x, **params)
    spec = PROCESSORS[name]
    p = spec.params_cls(**params)
    return spec.run(p, {"in": x})["out"]


def spiky_signal(n_ch=4, seconds=2.0, seed=1):
    """Noise plus negative and positive spikes at known places."""
    rng = np.random.default_rng(seed)
    n = int(FS_SPIKY * seconds)
    data = rng.normal(0, 5, size=(n_ch, n))
    shape_a = -80 * np.exp(-0.5 * ((np.arange(40) - 20) / 3) ** 2)          # negative spike
    shape_b = 90 * np.exp(-0.5 * ((np.arange(40) - 20) / 6) ** 2)          # wider, other sign
    for ch in range(n_ch):
        for k, pos in enumerate(range(1000, n - 1000, 997)):
            data[ch, pos:pos + 40] += shape_a if k % 2 == 0 else shape_b * (-1 if ch % 2 else 1)
    return SignalData(data=data.astype(np.float32), fs=FS_SPIKY, channels=list(range(1, n_ch + 1)))


def test_clustering_separates_two_shapes_and_roundtrips():
    x = spiky_signal(n_ch=2)
    s = run_out("Spike Detect", x, mode="Both", high=40, low=-40)
    c = run_out("Spike Cluster", s, algorithm="KMeans", n_clusters=2)
    assert isinstance(c, ClusterData) and c.n_spikes == s.n_spikes
    for ch in (1, 2):
        assert c.cluster_ids(ch) == [0, 1]
    m = [r for r in c.metrics if r["channel"] == 1]
    assert len(m) == 2 and all(r["n"] > 5 for r in m) and all(r["sil"] > 0.5 for r in m)
    # legacy PCA: SVD of centered waveforms, U*S
    X = s.waveforms[s.spike_channel == 1].astype(np.float64)
    U, S, _ = np.linalg.svd(X - X.mean(0), full_matrices=False)
    np.testing.assert_allclose(np.abs(c.features[c.spike_channel == 1]), np.abs(U[:, :2] * S[:2]), rtol=1e-6)
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "c.npz")
        c.save(p)
        c2 = DataObject.load(p)
        assert isinstance(c2, ClusterData)
        np.testing.assert_array_equal(c2.labels, c.labels)
        assert c2.metrics[0]["label"] == c.metrics[0]["label"]
    gmm = run_out("Spike Cluster", s, algorithm="GMM", n_clusters=2)
    assert gmm.cluster_ids(1) == [0, 1]
