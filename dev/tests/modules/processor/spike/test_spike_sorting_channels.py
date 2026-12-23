"""Spike sorting per channel: own thresholds (µV / MAD), only edited channels recomputed, and saved spikes /
clusters loaded back exactly as saved (with or without the recording)."""
import os
import tempfile

import numpy as np

from nims.framework.core.params import from_dict
from nims.framework.core.registry import PROCESSORS, find_reader
from nims.framework.datatype import ClusterData, DataObject
from nims.framework.graph.cache import OutputCache
from nims.framework.graph.model import DataNode, ProcessorNode
from nims.framework.io.writer_registry import write
from nims.modlib.internal.spike import spike_compute
from nims.modlib.internal.spike.spike_settings import FROM_FILE, OWN, SAVED, channel_detection, sorting_signature

from helpers.spike import close, cluster, detect, main_window, noisy_channels, pump, spiky_signal

OWN_MAD_2 = {"2": {"method": "MAD", "mode": "Low", "high": 50, "low": -50, "high_sd": 4, "low_sd": -4}}


# --- thresholds per channel -------------------------------------------------------------
def test_own_threshold_only_changes_that_channel():
    x = spiky_signal()
    base = detect(x, mode="Low", low=-40)
    s = detect(x, mode="Low", low=-40, thresholds={"2": {"method": "µV", "mode": "Low", "high": 50, "low": -1000}})
    assert 2 not in s.counts() and base.counts()[2] > 0
    for ch in (1, 3, 4):
        np.testing.assert_array_equal(s.peak_index[s.spike_channel == ch], base.peak_index[base.spike_channel == ch])
    assert s.detection["per_channel"]["2"]["low"] == -1000 and s.detection["per_channel"]["1"]["low"] == -40


def test_mad_threshold_follows_each_channels_noise():
    x = noisy_channels()
    s = detect(x, method="MAD", mode="Low", low_sd=-5.0)
    per = s.detection["per_channel"]
    for ch, sigma in zip((1, 2, 3), (5.0, 10.0, 20.0)):
        info = per[str(ch)]
        assert abs(info["sigma"] / sigma - 1) < 0.05, info
        assert abs(info["low_uv"] - (-5.0 * info["sigma"])) < 1e-6
    assert s.counts()[1] == s.counts()[2] == 19          # every injected −300 µV spike
    fixed = detect(x, mode="Low", low=-60)                # fixed −60 µV drowns channel 3 in noise crossings
    assert fixed.counts()[3] > 3 * s.counts()[3]


def test_editing_one_channel_recomputes_only_that_channel():
    x = spiky_signal(n_ch=6)
    calls = []
    real = spike_compute.channel_peaks
    spike_compute.channel_peaks = lambda x_, row, *a: calls.append(row) or real(x_, row, *a)
    try:
        detect(x, mode="Low", low=-40)
        assert sorted(calls) == list(range(6))
        calls.clear()
        detect(x, mode="Low", low=-40, thresholds={"4": {"method": "µV", "mode": "Low", "high": 50, "low": -60}})
        assert calls == [3]   # row of channel 4
    finally:
        spike_compute.channel_peaks = real


# --- saved spikes / clusters ----------------------------------------------------------------
def _sorted(x):
    s = detect(x, method="µV", mode="Both", high=40, low=-40, thresholds=OWN_MAD_2)
    return s, cluster(s, n_clusters=2)


def _same(a, b):
    np.testing.assert_array_equal(a.peak_index, b.peak_index)
    np.testing.assert_array_equal(a.spike_channel, b.spike_channel)
    np.testing.assert_array_equal(a.waveforms, b.waveforms)
    if isinstance(a, ClusterData):
        np.testing.assert_array_equal(a.labels, b.labels)


def test_saved_sorting_round_trip_npz_nwb_mat():
    _, c = _sorted(spiky_signal())
    with tempfile.TemporaryDirectory() as tmp:
        for fmt in ("NIMS .npz", "NWB", "MATLAB .mat"):
            path = write(c, os.path.join(tmp, "sorting"), format=fmt)
            loaded = find_reader(path).func(path)
            assert isinstance(loaded, ClusterData), fmt
            _same(c, loaded)
            assert sorting_signature(loaded) == sorting_signature(c)
            assert loaded.detection["per_channel"]["2"]["method"] == "MAD"


def test_saved_spikes_and_clusters_are_shown_without_recomputing():
    x = spiky_signal()
    s, c = _sorted(x)
    with tempfile.TemporaryDirectory() as tmp:
        loaded_s = DataObject.load(write(s, os.path.join(tmp, "spikes.npz")))
        loaded_c = DataObject.load(write(c, os.path.join(tmp, "clusters.npz")))
    calls = []
    real_peaks, real_cluster = spike_compute.channel_peaks, spike_compute.cluster_job
    spike_compute.channel_peaks = lambda *a: calls.append("peaks") or real_peaks(*a)
    spike_compute.cluster_job = lambda *a: calls.append("cluster") or real_cluster(*a)
    try:
        # Detection: saved spikes on "sorting" are shown as saved, with or without the recording
        _same(s, detect(x, sorting=loaded_s))
        _same(s, detect(None, sorting=loaded_s))
        # Clustering: a saved Clusters file as input is shown as saved
        _same(c, cluster(loaded_c))
        assert calls == []
        # settings loaded into the block (what the window does): channel 3 edited → only channel 3 detected
        spec = PROCESSORS["Spike Detection"]
        from nims.modules.processor.spike.spike_detection import from_sorting
        p = from_sorting(from_dict(spec.params_cls, {}), loaded_s)
        assert p["thresholds"]["2"]["method"] == SAVED and p["thresholds"]["2"]["orig"] == "MAD"
        th = dict(p["thresholds"], **{"3": {"method": "µV", "mode": "Low", "high": 40, "low": -1000}})
        out = detect(x, sorting=loaded_s, **dict(p, thresholds=th))
        assert calls == ["peaks"] and 3 not in out.counts()
        for ch in (1, 2, 4):
            np.testing.assert_array_equal(out.peak_index[out.spike_channel == ch], s.peak_index[s.spike_channel == ch])
        try:   # editing needs the recording
            detect(None, sorting=loaded_s, **dict(p, thresholds=th))
            raise AssertionError("expected an error")
        except ValueError as e:
            assert "Channel 3" in str(e)
        calls.clear()   # a changed snippet window cannot reuse the saved waveforms: every channel again
        detect(x, sorting=loaded_s, **dict(p, pre_ms=1.0))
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


# --- live window with saved spikes ---------------------------------------------------------------
def test_detection_window_loads_saved_spikes_and_edits_per_channel():
    x = spiky_signal()
    s, _ = _sorted(x)
    path = write(s, os.path.join(tempfile.mkdtemp(), "spikes.npz"))
    app, mw = main_window()
    g = mw.graph
    d = g.add_node(DataNode())
    d.data = x
    f = g.add_node(DataNode(path=path))
    v = g.add_node(ProcessorNode("Spike Detection"))
    g.connect(d, "out", v, "in")
    g.connect(f, "out", v, "sorting")
    w = mw.open_viewer(v)
    try:
        assert pump(app, lambda: w.spikes is not None and v.params.sorting_id == sorting_signature(s)), \
            w._status.text()
        assert channel_detection(v.params, 2)["source"] == FROM_FILE
        _same(s, w.spikes)
        w.pick_channel(2)
        assert w.panel.own.isChecked() and w.panel.source.text().startswith("As saved")
        # channel 2 was MAD in the file: its line sits at the recorded µV value
        line = w.traces.lines[(2, "low")]
        assert abs((line.value() - line.offset) - channel_detection(v.params, 2)["low"]) < 1e-3
        # drag channel 2's line: its own MAD threshold (× σ); the others stay as saved
        w.on_threshold_drag_finished(2, "low", -1000.0)
        d2 = channel_detection(v.params, 2)
        assert d2["source"] == OWN and d2["method"] == "MAD" and d2["low_sd"] < -20
        assert channel_detection(v.params, 1)["source"] == FROM_FILE
        assert pump(app, lambda: w.spikes is not None and 2 not in w.spikes.counts())
        w.redraw()
        assert not w.panel.revert.isHidden()          # the file has channel 2: "Revert to saved"
        w.revert_channel()
        assert channel_detection(v.params, 2)["source"] == FROM_FILE
        assert pump(app, lambda: w.spikes.counts().get(2) == s.counts()[2])
        # own threshold on channel 4 via the panel, then copy it to channels 1 and 3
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
    finally:
        close(w, mw)
