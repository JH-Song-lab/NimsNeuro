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


def _misplaced(seed=41, shift=12):
    """(recording, clusters) where every 3rd spike of channel 1 was marked `shift` samples late (cut there, in a
    cluster of its own: 1), plus one second detection of a well placed spike (also cluster 1)."""
    import dataclasses
    from nims.analysis.spike.detect import snippets
    from nims.analysis.spike.pca import pca_scores
    x = spiky_signal(seed=seed)
    c = cluster(detect(x, mode="Low", low=-40), n_clusters=1)
    ch1 = np.flatnonzero(c.spike_channel == 1)
    wrong = ch1[::3]
    peaks, labels = c.peak_index.copy(), c.labels.copy()
    peaks[wrong] += shift
    labels[wrong] = 1
    twin = ch1[1]
    peaks = np.append(peaks, peaks[twin] + shift)
    labels = np.append(labels, 1)
    waves = np.concatenate([c.waveforms, c.waveforms[:1]])
    for i in np.append(wrong, len(peaks) - 1):
        waves[i] = snippets(x.data[0], peaks[i:i + 1], c.pre, c.post)[0]
    chans = np.append(c.spike_channel, 1)
    feats = np.vstack([c.features, c.features[:1]])
    feats[chans == 1] = pca_scores(waves[chans == 1], feats.shape[1])   # as the clustering would see them
    bad = dataclasses.replace(c, peak_index=peaks, labels=labels, waveforms=waves, features=feats,
                              spike_channel=chans)
    return x, c, bad, wrong


def test_realign_finds_misplaced_spikes_again():
    from nims.analysis.spike.curation import apply_curation
    from nims.analysis.spike.realign import double_detections, realign_peaks, source_row
    x, good, bad, wrong = _misplaced()
    ch1 = np.flatnonzero(bad.spike_channel == 1)
    template = good.waveforms[good.spike_channel == 1].mean(axis=0)
    back = realign_peaks(x.data[0], bad.peak_index[wrong], template, bad.pre, bad.post, 30)
    np.testing.assert_array_equal(back, good.peak_index[wrong])        # found again where they belong
    assert list(double_detections(np.array([100, 104, 300]), np.array([101]), 2)) == [True, False, False]
    assert list(double_detections(np.array([500, 501, 900]), np.array([]), 2)) == [False, True, False]
    assert source_row(x, bad, 1, ch1) == 0
    assert source_row(dataclasses_scaled(x, 2.0), bad, 1, ch1) is None   # not the detection's signal

    moved = [int(p) for p in bad.peak_index[(bad.spike_channel == 1) & (bad.labels == 1)]]
    edit = {"op": "realign", "ch": "1", "peaks": moved, "to": 0, "within_ms": 1.0}
    out = apply_curation(bad, [edit], {}, {}, signal=x)
    on1 = out.spike_channel == 1
    assert set(out.labels[on1].tolist()) == {0}                         # one unit again
    np.testing.assert_array_equal(np.sort(out.peak_index[on1]), np.sort(good.peak_index[good.spike_channel == 1]))
    np.testing.assert_allclose(out.waveforms[on1].mean(axis=0), template, atol=1e-4)
    rec = out.clustering["curation"]
    assert rec["realigned"] == len(wrong) and rec["doubles"] == 1         # the second detection is removed
    # PCA of a re-detected spike: the clustering's projection (of the input waveforms) applied to its new one
    w1 = bad.waveforms[bad.spike_channel == 1].astype(np.float64)
    basis = np.linalg.svd(w1 - w1.mean(axis=0), full_matrices=False)[2][:2]
    i = np.flatnonzero(on1 & (out.peak_index == good.peak_index[wrong[0]]))[0]
    expected = (out.waveforms[i].astype(np.float64) - w1.mean(axis=0)) @ basis.T
    np.testing.assert_allclose(out.features[i], expected, rtol=1e-4, atol=1e-3)
    assert out.metrics[0]["n"] == int((good.spike_channel == 1).sum())
    # a later edit names a re-detected spike by its new peak
    later = {"op": "delete", "ch": "1", "peaks": [int(good.peak_index[wrong[0]])]}
    assert apply_curation(bad, [edit, later], {}, {}, signal=x).n_spikes == out.n_spikes - 1

    warnings = []
    same = apply_curation(bad, [edit], {}, {}, warn=warnings.append)    # no signal: not applied, said why
    np.testing.assert_array_equal(same.peak_index, bad.peak_index)
    assert "re-detection" in warnings[0] and "'signal'" in warnings[0]


def test_add_puts_missed_spikes_in_a_unit():
    from nims.analysis.spike.curation import apply_curation
    x = spiky_signal(seed=43)
    full = cluster(detect(x, mode="Low", low=-40), n_clusters=1)
    on1 = np.flatnonzero(full.spike_channel == 1)
    missed = on1[[2, 5, 9]]
    keep = np.ones(full.n_spikes, bool)
    keep[missed] = False
    import dataclasses
    part = dataclasses.replace(full, peak_index=full.peak_index[keep], waveforms=full.waveforms[keep],
                               spike_channel=full.spike_channel[keep], labels=full.labels[keep],
                               features=full.features[keep])
    true = full.peak_index[missed]
    clicks = [int(p) + d for p, d in zip(true, (-4, 3, 0))]           # clicked a little off
    already = int(part.peak_index[part.spike_channel == 1][0]) + 2       # a spike that is there already
    edit = {"op": "add", "ch": "1", "peaks": clicks + [already], "to": 0, "within_ms": 0.5}
    out = apply_curation(part, [edit], {}, {}, signal=x)
    rec = out.clustering["curation"]
    assert rec["added"] == 3 and rec["doubles"] == 1
    got = out.spike_channel == 1
    np.testing.assert_array_equal(np.sort(out.peak_index[got]), np.sort(full.peak_index[on1]))
    for p in true:
        i = np.flatnonzero(got & (out.peak_index == p))[0]
        np.testing.assert_array_equal(out.waveforms[i], full.waveforms[full.peak_index == p][0])
        assert out.labels[i] == 0
    assert out.metrics[0]["n"] == len(on1) and len(out.features) == out.n_spikes
    # a later edit names an added spike by its peak; a new unit gets its own number
    gone = {"op": "delete", "ch": "1", "peaks": [int(true[0])]}
    assert apply_curation(part, [edit, gone], {}, {}, signal=x).n_spikes == out.n_spikes - 1
    new = apply_curation(part, [dict(edit, peaks=clicks, to=1)], {}, {}, signal=x)
    assert sorted(r["label"] for r in new.metrics if r["channel"] == 1) == [0, 1]
    warnings = []
    apply_curation(part, [edit], {}, {}, warn=warnings.append)
    assert "added spike" in warnings[0]


def dataclasses_scaled(x, k):
    import dataclasses
    return dataclasses.replace(x, data=x.data * k)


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

        # Lines row: opacity / width / number of the waveform lines, drawn at once, stored as view settings
        shown, lines = w.out, w.waves.lines
        background = lambda: w.waves.plot.plotItem.listDataItems()[0].opts["pen"]   # noqa: E731
        auto_alpha = background().color().alpha()
        assert lines.opacity_text.text().startswith("Auto (") and not lines.auto.isEnabled()
        lines.opacity_slider.setValue(60)
        assert background().color().alpha() == 153 and lines.opacity_text.text() == "60 %"
        lines.width_slider.setValue(15)
        assert background().widthF() == 1.5 and lines.width_text.text() == "1.5 px"
        lines.drawn_box.setCurrentIndex(lines.drawn_box.findData(300))
        assert cur.params.wave_opacity == 0                       # stored once the sliders rest
        assert _pump(app, lambda: cur.params.wave_opacity == 60)
        assert (cur.params.wave_width, cur.params.max_drawn) == (1.5, 300)
        _pump(app, lambda: False, timeout=0.5)
        assert w.out is shown and background().color().alpha() == 153   # nothing recomputed, values kept
        lines.reset()
        assert _pump(app, lambda: cur.params.wave_opacity == 0 and cur.params.wave_width == 0.0)
        assert background().color().alpha() == auto_alpha and lines.opacity_text.text().startswith("Auto (")

        # PCA polygon: corners clicked around the points pick the spikes inside; Esc drops one being drawn
        fx, fy = w.features._xy(w.features.pool)
        w.features.poly_mode.setChecked(True)
        assert w.features.plot.gesture == "polygon" and w.features.plot.select_mode
        lo_x, hi_x, lo_y, hi_y = fx.min() - 1, fx.max() + 1, fy.min() - 1, fy.max() + 1
        mid = float(np.median(fx))
        for cx, cy in ((lo_x, lo_y), (mid, lo_y), (mid, hi_y), (lo_x, hi_y)):      # left half
            w.features.plot.add_corner(cx, cy)
        w.features.plot.close_polygon()
        assert set(w.picked.tolist()) == set(w.features.pool[fx < mid].tolist()) and len(w.picked)
        w.features.plot.add_corner(lo_x, lo_y)
        w.clear_picked()
        assert not w.features.plot.plotItem.getViewBox()._corners and len(w.picked) == 0
        w.features.poly_mode.setChecked(False)                                     # off: clicks pick one point
        assert not w.features.plot.select_mode

        # re-detect: picked spikes found again at the target unit's shape (the recording is the detection's signal)
        w.pick_units([(1, 0)])
        before = w.out
        w.pick_spikes(w.waves.pool[:3], False)
        assert w.redetect_btn.isEnabled()
        w.move_to.setCurrentIndex(w.move_to.findData(0))
        w.redetect_picked()
        e = cur.params.edits[-1]
        assert (e["op"], e["to"], len(e["peaks"]), e["within_ms"]) == ("realign", 0, 3, 1.0)
        assert _pump(app, lambda: w.out is not before)
        assert w.out.clustering["curation"]["realigned"] == 3 and len(w.picked) == 0
        assert "re-detected 3 spikes → unit 0" in w.edits.list.item(w.edits.list.count() - 1).text()
        w.pick_all()
        assert len(w.picked) == len(w.waves.pool) > 3
        sig, w.signal = w.signal, None                # without the recording: the button says what is missing
        w._enable()
        assert not w.redetect_btn.isEnabled() and "'signal'" in w.redetect_btn.toolTip()
        w.signal = sig

        # missed spike: Raw trace, step to an empty stretch, "+ Add spike", click → it joins the Move-to unit
        w.tabs.setCurrentWidget(w.trace)
        assert w.trace.ch == 1 and "spike(s)" in w.trace.info.text()
        x = d.data
        noise_at = int(w.out.peak_index[w.out.spike_channel == 1].max()) + 400   # nothing detected here
        o = w.out
        bump = o.waveforms[(o.spike_channel == 1) & (o.labels == 0)].mean(axis=0).astype(np.float32)
        here = slice(noise_at - o.pre, noise_at + o.post)
        x.data[0, here] += bump                                                  # a spike of unit 0's shape
        try:
            w.move_to.setCurrentIndex(w.move_to.findData(0))
            before, n_before = w.out, w.out.n_spikes
            w.trace.add_mode.setChecked(True)
            w.trace.add_at(float(getattr(x, "t0", 0.0)) + (noise_at + 3) / x.fs)
            assert cur.params.edits[-1]["op"] == "add" and cur.params.edits[-1]["to"] == 0
            assert _pump(app, lambda: w.out is not before)
            assert w.out.n_spikes == n_before + 1 and w.out.clustering["curation"]["added"] == 1
            unit0 = w.out.peak_index[(w.out.spike_channel == 1) & (w.out.labels == 0)]
            assert np.abs(unit0 - noise_at).min() <= 1
            assert "added 1 missed spike → unit 0" in w.edits.list.item(w.edits.list.count() - 1).text()
            centre = w.trace.centre
            w.trace.step(1)
            assert w.trace.centre > centre
        finally:
            x.data[0, here] -= bump
    finally:
        w.close()
        mw.live.wait(5000)
        mw.dirty = False
        mw.close()


def test_selection_geometry():
    from nims.analysis.spike.selection import crossing_line, nearest_waveform
    t = np.arange(10.0)
    waves = np.array([np.where(t < 5, 0.0, 10.0), np.where(t < 5, 0.0, -10.0), np.full(10, 3.0)])
    assert crossing_line(waves, t, (3, 5), (7, 5)).tolist() == [0]          # crosses the step up only
    assert crossing_line(waves, t, (6, 0), (6, 20)).tolist() == [0, 2]      # vertical cut at t = 6
    assert nearest_waveform(waves, t, 8, -9) == 1
    from nims.analysis.spike.selection import inside_polygon
    vee = [(0, 0), (2, 4), (4, 0), (2, 2)]                                   # concave: the notch is outside
    px, py = np.array([2.0, 2.0, 0.8, 3.6, 5.0]), np.array([3.0, 1.0, 1.0, 0.5, 1.0])
    assert inside_polygon(px, py, vee).tolist() == [0, 2, 3]
    assert inside_polygon(px, py, vee[:2]).tolist() == []                    # fewer than 3 corners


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
