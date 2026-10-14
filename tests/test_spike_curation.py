"""Spike Curation block (spike sorting step 3): edits, labels, unit metrics, correlograms, live window."""
import os

import numpy as np

from nims.analysis.spike.correlogram import correlogram, isi_histogram
from nims.analysis.spike.curation import channel_signature
from nims.core import load_plugins
from nims.core.params import from_dict
from nims.core.registry import PROCESSORS
from nims.graph.model import DataNode, Graph, ProcessorNode

from spike_fixtures import _pump, cluster, detect, spiky_signal

load_plugins()


def curate(c, **params):
    spec = PROCESSORS["Spike Curation"]
    return spec.run(from_dict(spec.params_cls, params), {"clusters": c})["clusters"]


def _clusters(seed=21):
    return cluster(detect(spiky_signal(seed=seed), mode="Both", high=40, low=-40), n_clusters=2)


def test_no_edits_keeps_everything_and_adds_unit_metrics():
    c = _clusters()
    out = curate(c)
    np.testing.assert_array_equal(out.labels, c.labels)
    r = out.metrics[0]
    assert r["group"] == "unsorted" and r["rate_hz"] > 0 and r["snr"] > 3 and r["isi_viol"] == 0.0
    assert out.history[-1]["op"] == "Spike Curation" and out.history[-1]["edits"] == 0


def test_delete_move_merge_split_and_labels():
    c = _clusters()
    m1 = c.spike_channel == 1
    peaks = c.peak_index[m1]
    lab = c.labels[m1]
    sig = {"1": channel_signature(c, 1)}
    # delete two wrong detections, move one spike to a new cluster 5, label units
    edits = [{"op": "delete", "ch": "1", "peaks": [int(peaks[0]), int(peaks[1])]},
             {"op": "move", "ch": "1", "peaks": [int(peaks[2])], "to": 5}]
    out = curate(c, edits=edits, groups={"1": {"0": "good", "5": "noise"}}, based_on=sig)
    assert out.n_spikes == c.n_spikes - 2 and int(peaks[0]) not in out.peak_index[out.spike_channel == 1]
    assert out.labels[(out.spike_channel == 1) & (out.peak_index == peaks[2])][0] == 5
    groups = {r["label"]: r["group"] for r in out.metrics if r["channel"] == 1}
    assert groups[0] == "good" and groups[5] == "noise" and groups[1] == "unsorted"
    assert out.history[-1]["deleted"] == 2 and out.history[-1]["moved"] == 1
    # other channels are untouched
    np.testing.assert_array_equal(out.labels[out.spike_channel == 2], c.labels[c.spike_channel == 2])
    # merge 0 and 1 → one unit (0); then split it in two again
    merged = curate(c, edits=[{"op": "merge", "ch": "1", "clusters": [0, 1]}], based_on=sig)
    assert set(merged.labels[merged.spike_channel == 1].tolist()) == {0}
    split = curate(c, edits=[{"op": "merge", "ch": "1", "clusters": [0, 1]},
                             {"op": "split", "ch": "1", "cluster": 0, "n": 2}], based_on=sig)
    parts = split.labels[split.spike_channel == 1]
    assert set(parts.tolist()) == {0, 1}
    # the split finds the two spike shapes again (same partition as the original clusters)
    same = (parts == lab).all() or (parts == 1 - lab).all()
    assert same


def test_changed_input_skips_label_edits_but_keeps_deletions():
    c = _clusters()
    peaks = c.peak_index[c.spike_channel == 1]
    edits = [{"op": "delete", "ch": "1", "peaks": [int(peaks[0])]},
             {"op": "merge", "ch": "1", "clusters": [0, 1]}]
    out = curate(c, edits=edits, based_on={"1": "0:00000000"})     # curated on another input
    assert out.n_spikes == c.n_spikes - 1
    assert set(out.labels[out.spike_channel == 1].tolist()) == {0, 1}
    assert out.history[-1]["skipped_channels"] == ["1"]


def test_isi_and_correlograms():
    t = np.arange(0, 10, 0.01)                      # 100 Hz regular train
    edges, counts = isi_histogram(t, bin_ms=1, max_ms=20)
    assert counts[9:11].sum() == len(t) - 1 and counts.sum() == len(t) - 1   # all ISIs at 10 ms
    centres, acg = correlogram(t, bin_ms=1, window_ms=25)
    assert acg[np.abs(centres) < 5].sum() == 0 and acg[np.abs(centres) < 15].sum() == 2 * (len(t) - 1)
    centres, ccg = correlogram(t, t + 0.0025, bin_ms=1, window_ms=5)   # lag in the middle of a bin
    assert ccg[np.argmin(np.abs(centres - 2.5))] == len(t) and ccg.sum() == len(t)


def test_window_pick_delete_move_label_merge_and_undo():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from nims.gui.main_window.window import MainWindow
    app = QApplication.instance() or QApplication([])
    mw = MainWindow()
    g: Graph = mw.graph
    d = g.add_node(DataNode())
    d.data = spiky_signal(n_ch=4, seconds=1.0, seed=33)
    det = g.add_node(ProcessorNode("Spike Detection", {"method": "µV", "mode": "Both", "high": 40.0, "low": -40.0}))
    clu = g.add_node(ProcessorNode("Spike Clustering", {"n_clusters": 2}))
    cur = g.add_node(ProcessorNode("Spike Curation"))
    g.connect(d, "out", det, "in")
    g.connect(det, "spikes", clu, "spikes")
    g.connect(clu, "clusters", cur, "clusters")
    g.connect(d, "out", cur, "signal")
    w = mw.open_viewer(cur)
    try:
        assert type(w).__name__ == "SpikeCurationWindow"
        assert _pump(app, lambda: w.out is not None), w._status.text()
        first = w.out
        n0 = first.n_spikes
        assert w.table.table.rowCount() == len(first.metrics) == 8
        # pick unit (1, 0) in the table → waveform / PCA views and correlograms show it
        w.table.select_units([(1, 0)])
        w.pick_units([(1, 0)])
        assert w.channel == 1 and len(w.waves.pool) == int(((first.spike_channel == 1) & (first.labels == 0)).sum())
        # a vertical cut through the peak, from 0 to past the peak, picks every spike of the unit
        t = first.waveform_time() * 1000
        mean = first.waveforms[w.waves.pool].mean(axis=0)
        k = int(np.argmax(np.abs(mean)))
        w.waves.plot.selected.emit("line", (t[k], 0.0), (t[k], 1.5 * mean[k]), False)
        assert len(w.picked) == len(w.waves.pool)
        # a slanted cut through the rising edge picks them too
        w.waves.plot.selected.emit("line", (t[k - 8], mean[k] / 2), (t[k], mean[k] / 2), False)
        assert len(w.picked) == len(w.waves.pool)
        # click picks one spike; the raw trace shows it
        w.waves.plot.clicked.emit(float(t[k]), float(first.waveforms[w.waves.pool[3], k]), False)
        assert len(w.picked) == 1 and "Spike at" in w.trace.info.text()
        # delete it
        gone = int(first.peak_index[w.picked[0]])
        w.delete_picked()
        assert cur.params.edits[-1]["op"] == "delete" and cur.params.based_on["1"]
        assert _pump(app, lambda: w.out is not first and w.out.n_spikes == n0 - 1)
        assert gone not in w.out.peak_index[w.out.spike_channel == 1]
        # move two spikes of channel 1 into a new unit
        pool = w.waves.pool
        w.pick_spikes(pool[:2], False)
        w.move_to.setCurrentIndex(w.move_to.findData(None))
        before = w.out
        w.move_picked()
        assert _pump(app, lambda: w.out is not before and 2 in set(w.out.labels[w.out.spike_channel == 1].tolist()))
        # label and merge
        w.table.select_units([(1, 0), (1, 1)])
        w.pick_units([(1, 0), (1, 1)])
        w.label_units("good")
        assert cur.params.groups["1"] == {"0": "good", "1": "good"}
        before = w.out
        w.merge_units()
        assert _pump(app, lambda: w.out is not before)
        assert 1 not in set(w.out.labels[w.out.spike_channel == 1].tolist())
        assert "merged units 0 + 1" in w.edits.list.item(w.edits.list.count() - 1).text()
        # undo the merge, then remove the first edit (the deletion) from the list
        w.undo()
        assert cur.params.edits[-1]["op"] == "move"
        w.remove_edit(0)
        assert all(e["op"] != "delete" for e in cur.params.edits)
        assert _pump(app, lambda: w.out.n_spikes == n0)
    finally:
        w.close()
        mw.live.wait(5000)
        mw.dirty = False
        mw.close()


def test_selection_geometry():
    from nims.analysis.spike.selection import crossing_line, inside_box, nearest_waveform
    t = np.arange(10.0)
    waves = np.array([np.where(t < 5, 0.0, 10.0), np.where(t < 5, 0.0, -10.0), np.full(10, 3.0)])
    assert crossing_line(waves, t, (3, 5), (7, 5)).tolist() == [0]          # crosses the step up only
    assert crossing_line(waves, t, (6, 0), (6, 20)).tolist() == [0, 2]      # vertical cut at t = 6
    assert nearest_waveform(waves, t, 8, -9) == 1
    assert inside_box(np.array([0, 1, 2]), np.array([0, 1, 2]), (0.5, 0.5), (3, 3)).tolist() == [1, 2]


def test_unit_table_marks_units_past_the_users_limits():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from nims.gui.viewers.spike_curation_units import UnitTable
    QApplication.instance() or QApplication([])
    rows = [{"channel": 1, "label": 0, "n": 100, "rate_hz": 5.0, "isi_viol": 0.5, "snr": 4.0, "p2p": 80.0,
             "iso": 30.0, "lratio": 0.01, "group": "unsorted"}]
    t = UnitTable()
    t.update_units(rows, {1: "1"})
    red = lambda col: t.table.item(0, col).foreground().color().name() == "#c62828"   # noqa: E731
    assert not red(5) and not red(6)
    t.update_units(rows, {1: "1"}, limits={"isi_viol": 0.2, "snr": 5.0, "iso": 20.0, "lratio": 0.05})
    assert red(5) and red(6) and not red(8) and "0.2 %" in t.hint.text()
    spec = PROCESSORS["Spike Curation"]
    from nims.core.params import is_view_only
    p = spec.params_cls()
    assert all(is_view_only(p, k) for k in ("max_isi_viol", "min_snr", "min_isolation", "max_lratio"))
    assert not is_view_only(p, "refractory_ms")
