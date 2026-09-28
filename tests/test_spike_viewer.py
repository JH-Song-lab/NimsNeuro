"""Spike Viewer block (legacy "Spike analysis" tab): compute outputs, annotations, live window."""
import dataclasses
import os
import time

import numpy as np

from nims.core import load_plugins
from nims.core.params import from_dict
from nims.core.registry import PROCESSORS
from nims.data import ClusterData, SignalData, SpikeData
from nims.data.annotations import annotate
from nims.graph.model import DataNode, Graph, ProcessorNode
from nims.processing.spike.cluster import cluster_spikes
from nims.processing.spike.detect import SpikeDetectParams, detect_spikes

load_plugins()
FS = 20000.0


def spiky_signal(n_ch=4, seconds=2.0, seed=1):
    """Noise plus negative and positive spikes at known places (as tests/test_processing.py)."""
    rng = np.random.default_rng(seed)
    n = int(FS * seconds)
    data = rng.normal(0, 5, size=(n_ch, n))
    shape_a = -80 * np.exp(-0.5 * ((np.arange(40) - 20) / 3) ** 2)
    shape_b = 90 * np.exp(-0.5 * ((np.arange(40) - 20) / 6) ** 2)
    for ch in range(n_ch):
        for k, pos in enumerate(range(1000, n - 1000, 997)):
            data[ch, pos:pos + 40] += shape_a if k % 2 == 0 else shape_b * (-1 if ch % 2 else 1)
    return SignalData(data=data.astype(np.float32), fs=FS, channels=list(range(1, n_ch + 1)))


def view(x, **params):
    spec = PROCESSORS["Spike Viewer"]
    p = from_dict(spec.params_cls, params)
    out = spec.run(p, {"in": x})
    assert set(out) == set(spec.outputs_for(p))
    return out


# --- compute ------------------------------------------------------------------------
def test_block_is_a_spike_viewer_with_param_dependent_outputs():
    spec = PROCESSORS["Spike Viewer"]
    assert spec.kind == "viewer" and spec.category == "Spike" and spec.window == "Spike Viewer"
    p = spec.params_cls()
    assert spec.outputs_for(p) == {"spikes": SpikeData}
    assert spec.outputs_for(dataclasses.replace(p, clustering=True)) == {"spikes": SpikeData, "clusters": ClusterData}


def test_spikes_output_matches_spike_detect_block():
    x = spiky_signal()
    out = view(x, mode="Both", high=40, low=-40)
    ref = PROCESSORS["Spike Detect"].run(SpikeDetectParams(mode="Both", high=40, low=-40), {"in": x})["out"]
    s = out["spikes"]
    assert "clusters" not in out and s.n_spikes == ref.n_spikes > 0
    np.testing.assert_array_equal(s.peak_index, ref.peak_index)
    np.testing.assert_array_equal(s.waveforms, ref.waveforms)
    assert s.history[-1]["op"] == "Spike Viewer"


def test_current_channel_only_and_channel_param():
    x = spiky_signal()
    s = view(x, mode="Low", low=-40, all_channels=False, channel="3")["spikes"]
    assert set(s.counts()) == {3}
    s = view(x, mode="Low", low=-40, all_channels=False, channel="")["spikes"]  # empty = first channel
    assert set(s.counts()) == {1}
    s = view(x, mode="Low", low=-40, all_channels=False, channel="nope")["spikes"]
    assert set(s.counts()) == {1}


def test_threshold_change_changes_detection():
    x = spiky_signal()
    a = view(x, mode="Low", low=-40)["spikes"]
    b = view(x, mode="Low", low=-1000)["spikes"]
    assert a.n_spikes > 0 and b.n_spikes == 0


def test_clustering_outputs_present_only_when_enabled():
    x = spiky_signal(n_ch=2)
    out = view(x, mode="Both", high=40, low=-40, clustering=True, cluster_all=True, n_clusters=2)
    c = out["clusters"]
    assert isinstance(c, ClusterData) and c.n_spikes == out["spikes"].n_spikes
    for ch in (1, 2):
        assert c.cluster_ids(ch) == [0, 1]
    assert {m["channel"] for m in c.metrics} == {1, 2}
    # legacy behaviour: only the shown channel is clustered
    c = view(x, mode="Both", high=40, low=-40, clustering=True, channel="2", n_clusters=2)["clusters"]
    assert c.cluster_ids(2) == [0, 1] and c.cluster_ids(1) == []
    assert np.all(c.labels[c.spike_channel == 1] == -1)
    # same result as the Spike Cluster block's algorithm
    ref = cluster_spikes(c, "KMeans", 2, 2, channels=[2])
    np.testing.assert_array_equal(c.labels, ref.labels)


def test_channel_switch_reuses_detection_and_clustering():
    x = spiky_signal()
    a = view(x, mode="Low", low=-40, channel="1", clustering=True, cluster_all=True)
    b = view(x, mode="Low", low=-40, channel="4", clustering=True, cluster_all=True)
    assert a["spikes"] is b["spikes"] and a["clusters"] is b["clusters"]


def test_one_spike_channel_does_not_crash():
    x = spiky_signal(n_ch=2, seconds=0.2)
    x.data[:] = np.random.default_rng(0).normal(0, 1, x.data.shape)
    x.data[1, 2000:2040] -= 100  # exactly one spike on channel 2
    out = view(x, mode="Low", low=-40, clustering=True, cluster_all=True, channel="2")
    assert out["spikes"].counts() == {2: 1}
    assert out["clusters"].cluster_ids(2) == [] and out["clusters"].metrics == []


def test_annotations_skip_bad_intervals_and_channels():
    x = spiky_signal()
    clean = view(x, mode="Low", low=-40)["spikes"]
    t_peaks = clean.peak_times[clean.spike_channel == 1]
    a, b = float(t_peaks[0]) - 0.001, float(t_peaks[2]) + 0.001
    y = annotate(x, intervals=[[a, b]], channels=[3])
    s = view(y, mode="Low", low=-40)["spikes"]
    assert 3 not in s.counts()
    assert not np.any((s.peak_times >= a) & (s.peak_times < b))
    keep = ~((clean.peak_times >= a) & (clean.peak_times < b)) & (clean.spike_channel != 3)
    assert keep.sum() < clean.n_spikes - clean.counts()[3]  # the interval really removed spikes
    np.testing.assert_array_equal(s.peak_index, clean.peak_index[keep])
    np.testing.assert_array_equal(s.spike_channel, clean.spike_channel[keep])
    assert s.bad_channels == [3] and s.bad_intervals == [[a, b]]
    # the detect function itself (used by the Spike Detect block) skips them too
    d = detect_spikes(y, SpikeDetectParams(mode="Low", low=-40))
    np.testing.assert_array_equal(d.peak_index, s.peak_index)


def test_cluster_skips_annotated_spikes():
    x = spiky_signal(n_ch=2)
    s = view(x, mode="Both", high=40, low=-40)["spikes"]
    t = s.peak_times
    a, b = float(t[0]) - 0.001, float(t[0]) + 0.3
    s2 = annotate(s, intervals=[[a, b]], channels=[2])
    c = cluster_spikes(s2, "KMeans", 2, 2)
    inside = (t >= a) & (t < b)
    assert inside.any() and np.all(c.labels[inside] == -1)
    assert np.all(c.labels[s.spike_channel == 2] == -1) and c.cluster_ids(1) == [0, 1]
    # no annotations: identical to plain clustering
    np.testing.assert_array_equal(cluster_spikes(s, "KMeans", 2, 2).labels,
                                  PROCESSORS["Spike Cluster"].run(
                                      PROCESSORS["Spike Cluster"].params_cls(n_clusters=2), {"in": s})["out"].labels)


# --- live window (offscreen) ----------------------------------------------------------
def _pump(app, cond, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    app.processEvents()
    return cond()


def build_viewer_window():
    """MainWindow + Data (synthetic spikes) → Highpass → Spike Viewer, window opened. Returns (app, mw, node, w)."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from nims.gui.main_window.window import MainWindow
    app = QApplication.instance() or QApplication([])
    mw = MainWindow()
    g: Graph = mw.graph
    d = g.add_node(DataNode())
    d.data = spiky_signal(n_ch=32, seconds=1.0)
    hp = g.add_node(ProcessorNode("Highpass"))
    v = g.add_node(ProcessorNode("Spike Viewer", {"mode": "Low", "low": -40.0}))
    g.connect(d, "out", hp, "in")
    g.connect(hp, "out", v, "in")
    w = mw.open_viewer(v)
    assert w is not None and type(w).__name__ == "SpikeViewerWindow"
    assert _pump(app, lambda: w.spikes is not None), w._status.text()
    return app, mw, v, w


def test_live_window_threshold_drag_and_clustering():
    app, mw, node, w = build_viewer_window()
    try:
        first = w.spikes
        assert first.n_spikes > 0 and w.channel == 1
        line = w.trace.lines["low"]
        assert line.scene() is not None and w.trace.lines["high"].scene() is None  # Low mode: one line
        # simulate a drag of the low threshold line, released at -1000 µV
        line.setValue(-1000.0)
        line.sigPositionChangeFinished.emit(line)
        assert node.params.low == -1000.0
        assert _pump(app, lambda: w.spikes is not first and w.spikes.n_spikes == 0), w._status.text()
        assert w.panel.low.value() == -1000.0
        w.on_threshold_drag_finished("low", -40.0)
        assert _pump(app, lambda: w.spikes.n_spikes == first.n_spikes)
        # channel click in the geometry grid → shown channel + parameter
        w.geometry.channelClicked.emit(5)
        assert w.channel == 5 and node.params.channel == "5"
        # another linked window selects a channel (legacy channelSelected across views)
        from nims.gui.viewers import channel_bus
        channel_bus.channelSelected.emit(9, None)
        assert w.channel == 9 and node.params.channel == "9" and w.panel.channel_box.currentText() == "9"
        w.geometry.channelClicked.emit(5)
        # Run Clustering (legacy button) → clustering on, "clusters" output appears
        w.clustering.n_clusters.setValue(2)
        w.clustering.run.click()
        assert node.params.clustering and "clusters" in node.outputs()
        assert _pump(app, lambda: w.clusters is not None and w.clusters.cluster_ids(5) == [0, 1])
        assert len(w.clustering.checks) == 2 and len(w.clustering.scatter_items) == 2
        w.clustering.checks[1].setChecked(True)  # legacy clusterToggled → mean overlay
        assert 1 in w.mean_items
        w.clustering.checks[1].setChecked(False)
        assert 1 not in w.mean_items
        # an upstream parameter change reaches the open window (live)
        hp = next(n for n in node.graph.nodes.values() if getattr(n, "processor", "") == "Highpass")
        old_signal = w.signal
        hp.set_params(dataclasses.replace(hp.params, freq=300.0))
        assert _pump(app, lambda: w.signal is not old_signal and w.clusters is not None)
        # clustering off → the "clusters" output disappears
        w.clustering.stop.click()
        assert not node.params.clustering and "clusters" not in node.outputs()
        assert _pump(app, lambda: w.clusters is None and not w.clustering.checks)
    finally:
        w.close()
        mw.live.wait(5000)
        mw.dirty = False
        mw.close()
