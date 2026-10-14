"""Spike Clustering block (spike sorting step 2): compute, per-channel reuse, saved clusters, live window."""
import os

import numpy as np

from nims.analysis.spike.cluster import cluster_spikes
from nims.core import load_plugins
from nims.data import ClusterData
from nims.data.annotations import annotate
from nims.graph.model import DataNode, Graph, ProcessorNode
from nims.viewers import spike_compute

from spike_fixtures import _pump, cluster, detect, spiky_signal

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
    from nims.analysis.spike.waveform_stats import MEDIAN_SE, average_waveform, draw_style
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
    from PySide6.QtWidgets import QApplication
    from nims.gui.main_window.window import MainWindow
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
        w.overview.channelClicked.emit(3)
        assert w.channel == 3 and clu.params.channel == "3" and w.channel_box.currentText() == "3"
        w.overview.stat_box.setCurrentText("Median ± SEM")
        assert clu.params.stat == "Median ± SEM"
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
    from nims.viewers.spike_compute import by_amplitude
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
