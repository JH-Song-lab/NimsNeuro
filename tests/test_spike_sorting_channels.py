"""Spike Viewer per channel: own thresholds (µV / MAD), per-channel clustering, only edited channels
recomputed, and a saved sorting loaded back exactly as saved (with or without the recording)."""
import dataclasses
import os
import tempfile

import numpy as np

from nims.core import load_plugins
from nims.core.params import from_dict, is_view_only
from nims.core.registry import PROCESSORS
from nims.data import ClusterData, DataObject, SignalData
from nims.io.writers import write
from nims.graph.cache import OutputCache
from nims.viewers import spike_compute
from nims.viewers.spike_settings import (FROM_FILE, OWN, SAVED, channel_clustering, channel_detection,
                                         settings_from_sorting, sorting_signature)

from test_spike_viewer import FS, _pump, spiky_signal

load_plugins()


def view(x=None, sorting=None, **params):
    spec = PROCESSORS["Spike Viewer"]
    p = from_dict(spec.params_cls, params)
    return spec.run(p, {"in": x, "sorting": sorting})


def noisy_channels(sigmas=(5.0, 10.0, 20.0), seconds=2.0, seed=3):
    """Gaussian noise of a different level per channel, plus big negative spikes every 0.1 s."""
    rng = np.random.default_rng(seed)
    n = int(FS * seconds)
    data = np.stack([rng.normal(0, s, n) for s in sigmas])
    shape = -300 * np.exp(-0.5 * ((np.arange(40) - 20) / 3) ** 2)
    for ch in range(len(sigmas)):
        for pos in range(1000, n - 1000, 2000):
            data[ch, pos:pos + 40] += shape
    return SignalData(data=data.astype(np.float32), fs=FS, channels=list(range(1, len(sigmas) + 1)))


# --- thresholds per channel -------------------------------------------------------------
def test_own_threshold_only_changes_that_channel():
    x = spiky_signal()
    base = view(x, mode="Low", low=-40)["spikes"]
    own = view(x, mode="Low", low=-40, thresholds={"2": {"method": "µV", "mode": "Low", "high": 50, "low": -1000}})
    s = own["spikes"]
    assert 2 not in s.counts() and base.counts()[2] > 0
    for ch in (1, 3, 4):
        np.testing.assert_array_equal(s.peak_index[s.spike_channel == ch], base.peak_index[base.spike_channel == ch])
    assert s.detection["per_channel"]["2"]["low"] == -1000
    assert s.detection["per_channel"]["1"]["low"] == -40


def test_mad_threshold_follows_each_channels_noise():
    x = noisy_channels()
    s = view(x, method="MAD", mode="Low", low_sd=-5.0)["spikes"]
    per = s.detection["per_channel"]
    for ch, sigma in zip((1, 2, 3), (5.0, 10.0, 20.0)):
        info = per[str(ch)]
        assert abs(info["sigma"] / sigma - 1) < 0.05, info
        assert abs(info["low_uv"] - (-5.0 * info["sigma"])) < 1e-6
    # every injected spike (−300 µV) is found on the quiet channels; the loud one (5σ = −100 µV) too
    assert s.counts()[1] == s.counts()[2] == 19
    # fixed −60 µV would drown channel 3 in noise crossings
    fixed = view(x, mode="Low", low=-60)["spikes"]
    assert fixed.counts()[3] > 3 * s.counts()[3]


def test_editing_one_channel_recomputes_only_that_channel():
    x = spiky_signal(n_ch=6)
    calls = []
    real = spike_compute.channel_peaks

    def counting(x_, row, *a):
        calls.append(row)
        return real(x_, row, *a)

    spike_compute.channel_peaks = counting
    try:
        view(x, mode="Low", low=-40)
        assert sorted(calls) == list(range(6))
        calls.clear()
        view(x, mode="Low", low=-40, thresholds={"4": {"method": "µV", "mode": "Low", "high": 50, "low": -60}})
        assert calls == [3]   # row of channel 4
        calls.clear()
        view(x, mode="Low", low=-40, thresholds={"4": {"method": "µV", "mode": "Low", "high": 50, "low": -60}},
             clustering=True, cluster_all=True)  # clustering on: detection reused entirely
        assert calls == []
    finally:
        spike_compute.channel_peaks = real


# --- clustering per channel ---------------------------------------------------------------
def test_clustering_per_channel_settings_and_kept_channels():
    x = spiky_signal()
    out = view(x, mode="Both", high=40, low=-40, clustering=True, n_clusters=2,
               cluster_channels=["1", "3"], cluster_settings={"3": {"algorithm": "GMM", "n_clusters": 3, "n_pcs": 3}})
    c = out["clusters"]
    assert c.cluster_ids(1) == [0, 1] and len(c.cluster_ids(3)) == 3 and c.cluster_ids(2) == []
    assert c.clustering["per_channel"]["3"]["algorithm"] == "GMM"
    assert c.features.shape[1] == 3
    # the shown channel no longer matters once channels were chosen
    p = from_dict(PROCESSORS["Spike Viewer"].params_cls, dict(clustering=True, cluster_channels=["1"], channel="2"))
    assert is_view_only(p, "channel")
    assert not is_view_only(dataclasses.replace(p, cluster_channels=[]), "channel")  # legacy: shown channel


# --- saved sortings ------------------------------------------------------------------------
def _sorted(x):
    return view(x, method="µV", mode="Both", high=40, low=-40, clustering=True, n_clusters=2, cluster_all=True,
                thresholds={"2": {"method": "MAD", "mode": "Low", "high": 50, "low": -50, "high_sd": 4, "low_sd": -4}})


def _same(a, b):
    np.testing.assert_array_equal(a.peak_index, b.peak_index)
    np.testing.assert_array_equal(a.spike_channel, b.spike_channel)
    np.testing.assert_array_equal(a.waveforms, b.waveforms)
    if isinstance(a, ClusterData):
        np.testing.assert_array_equal(a.labels, b.labels)


def test_saved_sorting_round_trip_npz_and_nwb():
    x = spiky_signal()
    c = _sorted(x)["clusters"]
    with tempfile.TemporaryDirectory() as tmp:
        for fmt in ("NIMS .npz", "NWB", "MATLAB .mat"):
            path = write(c, os.path.join(tmp, "sorting"), format=fmt)
            from nims.core.registry import find_reader
            loaded = find_reader(path).func(path)
            assert isinstance(loaded, ClusterData), fmt
            _same(c, loaded)
            assert sorting_signature(loaded) == sorting_signature(c)
            assert loaded.detection["per_channel"]["2"]["method"] == "MAD"


def test_connected_sorting_is_shown_as_saved_without_recomputing():
    x = spiky_signal()
    c = _sorted(x)["clusters"]
    with tempfile.TemporaryDirectory() as tmp:
        path = write(c, os.path.join(tmp, "sorting.npz"))
        loaded = DataObject.load(path)
    calls = []
    real_peaks, real_cluster = spike_compute.channel_peaks, spike_compute.cluster_job
    spike_compute.channel_peaks = lambda *a: calls.append("peaks") or real_peaks(*a)
    spike_compute.cluster_job = lambda *a: calls.append("cluster") or real_cluster(*a)
    try:
        # block params at their defaults (window not opened): the sorting is shown as it is
        out = view(x, sorting=loaded, clustering=True)
        _same(c, out["clusters"])
        assert calls == []
        # settings loaded into the block (what the window does): same result, still nothing recomputed
        p = settings_from_sorting(from_dict(PROCESSORS["Spike Viewer"].params_cls, {}), loaded)
        assert p["clustering"] and p["thresholds"]["2"]["method"] == SAVED and p["thresholds"]["2"]["orig"] == "MAD"
        out = view(x, sorting=loaded, **p)
        _same(c, out["clusters"])
        assert calls == []
        # without the recording: still the saved sorting
        _same(c, view(None, sorting=loaded, **p)["clusters"])
        # edit channel 3 only: only channel 3 is detected and clustered again
        th = dict(p["thresholds"], **{"3": {"method": "µV", "mode": "Low", "high": 40, "low": -1000}})
        cs = {k: v for k, v in p["cluster_settings"].items() if k != "3"}
        out = view(x, sorting=loaded, **dict(p, thresholds=th, cluster_settings=cs))
        assert calls == ["peaks"]   # channel 3 has no spikes left, so nothing to cluster
        s = out["clusters"]
        assert 3 not in s.counts()
        for ch in (1, 2, 4):
            m, n = s.spike_channel == ch, c.spike_channel == ch
            np.testing.assert_array_equal(s.peak_index[m], c.peak_index[n])
            np.testing.assert_array_equal(s.labels[m], c.labels[n])
        # editing needs the recording
        try:
            view(None, sorting=loaded, **dict(p, thresholds=th))
            raise AssertionError("expected an error")
        except ValueError as e:
            assert "Channel 3" in str(e)
        # a changed snippet window cannot reuse the saved waveforms: everything is detected again
        calls.clear()
        out = view(x, sorting=loaded, **dict(p, pre_ms=1.0))
        assert calls.count("peaks") == 4
    finally:
        spike_compute.channel_peaks, spike_compute.cluster_job = real_peaks, real_cluster


def test_cache_budget_can_change():
    c = OutputCache(budget_bytes=10_000)
    c.put("a", {"x": np.zeros(1000)})   # 8000 bytes
    assert len(c) == 1
    c.set_budget(4000)
    assert len(c) == 0 and c.used_bytes == 0
    c.set_budget(3 * 1024 ** 3)
    assert c.budget == 3 * 1024 ** 3


# --- live window with a saved sorting --------------------------------------------------------
def test_window_loads_connected_sorting_and_edits_per_channel():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from nims.gui.main_window.window import MainWindow
    from nims.graph.model import DataNode, ProcessorNode

    x = spiky_signal()
    c = _sorted(x)["clusters"]
    tmp = tempfile.mkdtemp()
    path = write(c, os.path.join(tmp, "sorting.npz"))
    app = QApplication.instance() or QApplication([])
    mw = MainWindow()
    g = mw.graph
    d = g.add_node(DataNode())
    d.data = x
    f = g.add_node(DataNode(path=path))
    v = g.add_node(ProcessorNode("Spike Viewer"))
    g.connect(d, "out", v, "in")
    g.connect(f, "out", v, "sorting")
    w = mw.open_viewer(v)
    try:
        assert _pump(app, lambda: w.clusters is not None and v.params.sorting_id == sorting_signature(c)), \
            w._status.text()
        p = v.params
        assert p.clustering and channel_detection(p, 2)["source"] == FROM_FILE
        assert channel_clustering(p, 1)["source"] == FROM_FILE
        _same(c, w.clusters)
        assert w.panel.own.isChecked() and w.panel.source.text().startswith("As saved")
        assert w.channel_table.table.rowCount() == 4
        # channel 2 was MAD in the file: the line sits at the recorded µV value
        w.pick_channel(2)
        hi_lo = channel_detection(v.params, 2)
        assert w.trace.lines["low"].scene() is not None
        assert abs(w.trace.lines["low"].value() - hi_lo["low"]) < 1e-3
        # drag channel 2's line: it becomes its own MAD threshold (× σ), the rest stays as saved
        w.on_threshold_drag_finished("low", -1000.0)
        d2 = channel_detection(v.params, 2)
        assert d2["source"] == OWN and d2["method"] == "MAD" and d2["low_sd"] < -20
        assert channel_detection(v.params, 1)["source"] == FROM_FILE
        assert _pump(app, lambda: w.spikes is not None and 2 not in w.spikes.counts())
        assert not w.panel.revert.isHidden()   # the file has channel 2: "Revert to saved" is offered
        # revert brings the file's channel 2 back
        w.revert_channel()
        assert channel_detection(v.params, 2)["source"] == FROM_FILE
        assert _pump(app, lambda: w.spikes.counts().get(2) == c.counts()[2])
        assert w.panel.revert.isHidden()
        # own threshold on channel 4 via the panel check box, then copy it to channels 1 and 3
        w.pick_channel(4)
        w.toggle_own_threshold(False)
        assert channel_detection(v.params, 4)["source"] == "all"
        w.toggle_own_threshold(True)
        w.edit_detection({"low": -55.0})
        assert v.params.thresholds["4"]["low"] == -55.0
        w.copy_threshold_to([1, 3])
        assert v.params.thresholds["1"]["low"] == -55.0 and v.params.thresholds["3"]["low"] == -55.0
        w.reset_thresholds([1])
        assert "1" not in v.params.thresholds
        # clustering: clear the shown channel, run it again with its own settings
        w.clear_clustering()
        assert "4" not in v.params.cluster_channels
        w.run_clustering(dict(algorithm="KMeans", n_clusters=3, n_pcs=2, own=True, all=False))
        assert v.params.cluster_settings["4"]["n_clusters"] == 3 and "4" in v.params.cluster_channels
        assert _pump(app, lambda: w.clusters is not None and len(w.clusters.cluster_ids(4)) == 3)
    finally:
        w.close()
        mw.live.wait(5000)
        mw.dirty = False
        mw.close()
