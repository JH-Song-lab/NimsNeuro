"""Spike Clustering block (spike sorting step 2): compute, per-channel reuse, saved clusters, live window."""
import os

import numpy as np

from nims.core import load_plugins
from nims.core.params import from_dict
from nims.core.registry import PROCESSORS
from nims.data import ClusterData
from nims.graph.model import DataNode, Graph, ProcessorNode
from nims.viewers import spike_compute

from test_spike_viewer import _pump, spiky_signal

load_plugins()


def detect(x, **params):
    spec = PROCESSORS["Spike Detection"]
    return spec.run(from_dict(spec.params_cls, params), {"in": x})["spikes"]


def cluster(s, **params):
    spec = PROCESSORS["Spike Clustering"]
    return spec.run(from_dict(spec.params_cls, params), {"spikes": s})["clusters"]


def test_matches_the_spike_viewer():
    x = spiky_signal()
    spikes = detect(x, mode="Both", high=40, low=-40)
    c = cluster(spikes, n_clusters=2)
    v = PROCESSORS["Spike Viewer"]
    ref = v.run(from_dict(v.params_cls, {"mode": "Both", "high": 40, "low": -40, "clustering": True,
                                         "cluster_all": True, "n_clusters": 2}), {"in": x})["clusters"]
    np.testing.assert_array_equal(c.labels, ref.labels)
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
    det = g.add_node(ProcessorNode("Spike Detection", {"mode": "Both", "high": 40.0, "low": -40.0}))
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
