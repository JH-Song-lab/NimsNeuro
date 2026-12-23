"""Spike Curation block (spike sorting step 3): edits, labels, unit metrics, correlograms, live window."""
import dataclasses
import os

import numpy as np

from nims.modlib.internal.spike.correlogram import correlogram, isi_histogram
from nims.modlib.internal.spike.curation import channel_signature
from nims.modlib.internal.spike.spike_settings import sorting_signature
from nims.framework.core import load_plugins
from nims.framework.core.params import from_dict
from nims.framework.core.registry import PROCESSORS
from nims.framework.graph.model import DataNode, Graph, ProcessorNode

from helpers.spike import _pump, cluster, detect, spiky_signal

load_plugins()


class _Click:
    """A left click on the strip at time t (s), as pyqtgraph hands it to the view box."""

    def __init__(self, strip, t: float, modifiers=None):
        from PySide6.QtCore import QPointF, Qt
        self._pos = strip.vb.mapViewToScene(QPointF(t, 0.0))
        self._mods = modifiers if modifiers is not None else Qt.NoModifier
        self._button = Qt.LeftButton

    def button(self):
        return self._button

    def scenePos(self):
        return self._pos

    def modifiers(self):
        return self._mods

    def accept(self):
        pass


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


def test_rates_count_the_good_time_only():
    """Spikes are not looked for in bad intervals: the firing rate and the presence ratio leave them out too."""
    from nims.framework.datatype.annotations import annotate
    from nims.modlib.internal.spike.curation import good_time
    x = spiky_signal(seed=21)
    dur = x.n_samples / x.fs
    gap = annotate(x, intervals=[[x.t0 + dur / 4, x.t0 + dur / 2]])                  # a quarter marked bad
    full = curate(cluster(detect(x, mode="Both", high=40, low=-40), n_clusters=2))
    cut = curate(cluster(detect(gap, mode="Both", high=40, low=-40), n_clusters=2))
    assert cut.detection["bad_s"] == [[round(dur / 4, 6), round(dur / 2, 6)]]
    n = {(r["channel"], r["label"]): r for r in cut.metrics}
    for r in cut.metrics:
        spikes = int(np.sum((cut.spike_channel == r["channel"]) & (cut.labels == r["label"])))
        assert abs(r["rate_hz"] - spikes / (0.75 * dur)) < 1e-3, r
    assert n and all(r["rate_hz"] > 0 for r in full.metrics)
    np.testing.assert_allclose(good_time(np.array([1.0, 3.0, 9.0]), [(2.0, 4.0)]), [1.0, 2.0, 7.0])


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
    from nims.modlib.internal.spike.detect import snippets
    from nims.modlib.internal.spike.pca import pca_scores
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
    from nims.modlib.internal.spike.curation import apply_curation
    from nims.modlib.internal.spike.realign import double_detections, realign_peaks, source_row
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
    from nims.modlib.internal.spike.curation import apply_curation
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
    import pyqtgraph as pg
    from PySide6.QtWidgets import QApplication
    from nims.framework.gui import plot_theme
    from nims.framework.gui.main_window.window import MainWindow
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
        # click picks one spike
        w.waves.plot.clicked.emit(float(t[k]), float(first.waveforms[w.waves.pool[3], k]), False)
        assert len(w.picked) == 1
        # the strip on top: channel 1's whole trace, the spikes in view coloured by unit, the picked one dark
        # and in the middle of the view
        strip, fs = w.strip, first.fs
        assert strip.ch == 1 and len(strip.curve.xData) == d.data.n_samples
        strip.plot.setXRange(0, 0.05, padding=0)                     # zoomed in: picking keeps the zoom
        w.waves.plot.clicked.emit(float(t[k]), float(first.waveforms[w.waves.pool[3], k]), False)
        t_pick = float(first.peak_index[w.picked[0]]) / fs
        a, b = strip.vb.viewRange()[0]
        assert abs((a + b) / 2 - t_pick) < 1e-6 and abs(b - a - 0.05) < 1e-6 and "1 picked" in strip.info.text()
        pens = lambda: {it.opts["pen"].color().name() for it in strip.items}   # noqa: E731
        assert pens() == {pg.mkColor(plot_theme.DARK).name()}                  # the picked spike, dark
        # several picked spikes: from the first to the last
        pool = w.waves.pool
        far = [int(pool[0]), int(pool[-1])]
        w.pick_spikes(np.array(far), False)
        t_far = first.peak_index[far] / fs
        a, b = strip.vb.viewRange()[0]
        assert a < t_far.min() < t_far.max() < b and b - a < 1.2 * (t_far.max() - t_far.min()) + 0.01
        assert len(pens()) == 2                       # the shown unit's other spikes in its colour; unit 1: grey
        # many spikes in view (zoomed far out): dots at the peaks instead of waveforms
        from nims.modlib.internal.windows import spike_curation_strip
        limit, spike_curation_strip.SEGMENT_LIMIT = spike_curation_strip.SEGMENT_LIMIT, 3
        try:
            strip.refresh()
            assert strip.items and all(isinstance(it, pg.ScatterPlotItem) for it in strip.items)
            assert "dots at the peaks" in strip.info.text()
        finally:
            spike_curation_strip.SEGMENT_LIMIT = limit
        # the strip shows (and picks) only the units shown: unit 0 here, unit 1 stays grey
        on1 = np.flatnonzero(first.spike_channel == 1)
        u0 = on1[first.labels[on1] == 0]
        u0 = u0[np.argsort(first.peak_index[u0])]
        assert set(strip._idx.tolist()) == set(u0.tolist())
        # picking in the strip: a click picks the spike there, Shift adds, a stretch (Ctrl+drag) picks every
        # spike in it; the strip keeps its view; a click on nothing clears the picked spikes
        view = strip.vb.viewRange()[0]
        strip.pick_at(first.peak_index[u0[1]] / fs + 0.0002)
        assert w.picked.tolist() == [u0[1]]
        strip.pick_at(t_far[0], additive=True)
        assert sorted(w.picked.tolist()) == sorted([u0[1], far[0]]) and strip.vb.viewRange()[0] == view
        strip.pick_range(0.1, 0.5)
        assert set(w.picked.tolist()) == set(u0[(first.peak_index[u0] >= 0.1 * fs) & (first.peak_index[u0] <= 0.5 * fs)])
        strip.pick_at(-1.0, additive=True)                            # Shift on nothing: kept
        assert len(w.picked) > 1
        strip.pick_at(-1.0)
        assert len(w.picked) == 0
        w.pick_spikes(u0[:2], False)                                  # on nothing in the waveform / PCA views too
        w.waves.plot.clicked.emit(float(t[k]), 1e6, False)
        assert len(w.picked) == 0
        w.pick_spikes(u0[:2], False)
        w.features.plot.clicked.emit(1e9, 1e9, False)
        assert len(w.picked) == 0
        # spike by spike (← / →): from the picked spike to the next / previous one of the unit; the strip follows
        w.pick_spikes(u0[[3]], False)
        w.step_spike(1)
        assert w.picked.tolist() == [u0[4]] and strip.step_info.text() == f"5 / {len(u0)}"
        a, b = strip.vb.viewRange()[0]
        assert abs((a + b) / 2 - first.peak_index[u0[4]] / fs) < 1e-6 or a <= first.peak_index[u0[4]] / fs <= b
        w.step_spike(-1)
        w.step_spike(-1)
        assert w.picked.tolist() == [u0[2]]
        w.clear_picked()                                              # e.g. deleted: goes on from where it was
        w.step_spike(1)
        assert w.picked.tolist() == [u0[3]]
        w.pick_spikes(u0[[-1]], False)
        w.step_spike(1)                                               # the last one: stays
        assert w.picked.tolist() == [u0[-1]] and "No later spike" in w._status.text()
        keys = {a.shortcut().toString() for a in w.actions()}
        assert {"Left", "Right"} <= keys
        w.waves.plot.clicked.emit(float(t[k]), float(first.waveforms[w.waves.pool[3], k]), False)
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

        # the clusters change upstream after channel 1 was curated: its labels / moves are no longer applied
        # (the status says so); the next change there starts its curation again instead of doing nothing
        saved = (list(cur.params.edits), {k: dict(v) for k, v in cur.params.groups.items()}, dict(cur.params.based_on))
        cur.set_params(dataclasses.replace(cur.params, based_on={"1": "0:00000000"}))
        assert _pump(app, lambda: w.out.clustering["curation"]["skipped_channels"] == ["1"])
        assert "changed since it was curated" in w._status.text()
        w.table.select_units([(1, 0)])
        w.pick_units([(1, 0)])
        w.label_units("noise")
        assert cur.params.groups["1"] == {"0": "noise"} and cur.params.based_on["1"] != "0:00000000"
        assert all(e["ch"] != "1" or e["op"] == "delete" for e in cur.params.edits)   # its old move is dropped
        assert _pump(app, lambda: not w.out.clustering["curation"]["skipped_channels"])
        assert {r["label"]: r["group"] for r in w.out.metrics if r["channel"] == 1}[0] == "noise"
        assert "dropped" in w._status.text()
        relabelled = w.out
        w.undo()                                              # Ctrl+Z: the old curation is back
        assert cur.params.based_on["1"] == "0:00000000"
        cur.set_params(dataclasses.replace(cur.params, edits=saved[0], groups=saved[1], based_on=saved[2]))
        assert _pump(app, lambda: w.out is not relabelled and not w.out.clustering["curation"]["skipped_channels"])
        _pump(app, lambda: False, timeout=0.5)                # nothing more on its way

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

        # missed spike: "+ Add spike" over the strip, click it → it joins the Move-to unit (no Raw trace tab any more)
        assert [w.tabs.tabText(i).split(" (")[0] for i in range(w.tabs.count())] == ["Correlograms", "Edits"]
        assert w.strip.ch == 1
        x = d.data
        noise_at = int(w.out.peak_index[w.out.spike_channel == 1].max()) + 400   # nothing detected here
        o = w.out
        bump = o.waveforms[(o.spike_channel == 1) & (o.labels == 0)].mean(axis=0).astype(np.float32)
        here = slice(noise_at - o.pre, noise_at + o.post)
        x.data[0, here] += bump                                                  # a spike of unit 0's shape
        try:
            w.move_to.setCurrentIndex(w.move_to.findData(0))
            before, n_before = w.out, w.out.n_spikes
            w.strip.add_mode.setChecked(True)
            w.strip.vb.mouseClickEvent(_Click(w.strip, float(getattr(x, "t0", 0.0)) + (noise_at + 3) / x.fs))
            assert cur.params.edits[-1]["op"] == "add" and cur.params.edits[-1]["to"] == 0
            assert _pump(app, lambda: w.out is not before)
            assert w.out.n_spikes == n_before + 1 and w.out.clustering["curation"]["added"] == 1
            unit0 = w.out.peak_index[(w.out.spike_channel == 1) & (w.out.labels == 0)]
            assert np.abs(unit0 - noise_at).min() <= 1
            assert "added 1 missed spike → unit 0" in w.edits.list.item(w.edits.list.count() - 1).text()
            w.strip.add_mode.setChecked(False)
        finally:
            x.data[0, here] -= bump
    finally:
        w.close()
        mw.live.wait(5000)
        mw.dirty = False
        mw.close()


def test_selection_geometry():
    from nims.modlib.internal.spike.selection import crossing_line, nearest_waveform
    t = np.arange(10.0)
    waves = np.array([np.where(t < 5, 0.0, 10.0), np.where(t < 5, 0.0, -10.0), np.full(10, 3.0)])
    assert crossing_line(waves, t, (3, 5), (7, 5)).tolist() == [0]          # crosses the step up only
    assert crossing_line(waves, t, (6, 0), (6, 20)).tolist() == [0, 2]      # vertical cut at t = 6
    assert nearest_waveform(waves, t, 8, -9) == 1
    from nims.modlib.internal.spike.selection import inside_polygon
    vee = [(0, 0), (2, 4), (4, 0), (2, 2)]                                   # concave: the notch is outside
    px, py = np.array([2.0, 2.0, 0.8, 3.6, 5.0]), np.array([3.0, 1.0, 1.0, 0.5, 1.0])
    assert inside_polygon(px, py, vee).tolist() == [0, 2, 3]
    assert inside_polygon(px, py, vee[:2]).tolist() == []                    # fewer than 3 corners


def test_unit_table_marks_units_past_the_users_limits():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from nims.modlib.internal.windows.spike_curation_units import UnitTable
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
    from nims.framework.core.params import is_view_only
    p = spec.params_cls()
    assert all(is_view_only(p, k) for k in ("max_isi_viol", "min_snr", "min_isolation", "max_lratio"))
    assert not is_view_only(p, "refractory_ms")


def test_renumber_gives_a_unit_another_number_or_swaps_two():
    c = _clusters()
    sig = {"1": channel_signature(c, 1)}
    m1 = c.spike_channel == 1
    out = curate(c, edits=[{"op": "renumber", "ch": "1", "cluster": 0, "to": 7}], based_on=sig)
    np.testing.assert_array_equal(out.labels[m1], np.where(c.labels[m1] == 0, 7, c.labels[m1]))
    assert {r["label"] for r in out.metrics if r["channel"] == 1} == {1, 7}
    swapped = curate(c, edits=[{"op": "renumber", "ch": "1", "cluster": 0, "to": 1}], based_on=sig)
    np.testing.assert_array_equal(swapped.labels[m1], 1 - c.labels[m1])        # taken: the two swap, none merge
    np.testing.assert_array_equal(swapped.labels[~m1], c.labels[~m1])         # other channels untouched
    assert swapped.history[-1]["renumbered"] == 1


def test_window_unit_check_boxes_colours_numbers_and_correlogram_window():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    from nims.framework.gui.main_window.window import MainWindow
    from nims.modlib.internal.windows.spike_curation_checks import auto_window
    app = QApplication.instance() or QApplication([])
    mw = MainWindow()
    g: Graph = mw.graph
    d = g.add_node(DataNode())
    d.data = spiky_signal(n_ch=4, seconds=2.0, seed=33)
    det = g.add_node(ProcessorNode("Spike Detection", {"method": "µV", "mode": "Both", "high": 40.0, "low": -40.0}))
    clu = g.add_node(ProcessorNode("Spike Clustering", {"n_clusters": 2}))
    cur = g.add_node(ProcessorNode("Spike Curation"))
    g.connect(d, "out", det, "in")
    g.connect(det, "spikes", clu, "spikes")
    g.connect(clu, "clusters", cur, "clusters")
    g.connect(d, "out", cur, "signal")
    w = mw.open_viewer(cur)
    try:
        assert _pump(app, lambda: w.out is not None), w._status.text()
        t = w.table.table

        def row(key):
            return next(r for r in range(t.rowCount()) if w.table._row_key(r) == key)

        def tick(key, on=True):
            t.item(row(key), 0).setCheckState(Qt.Checked if on else Qt.Unchecked)

        # check boxes: several units of one channel; one of another channel takes over; a row click picks one
        tick((1, 0))
        tick((1, 1))
        assert w.units == [(1, 0), (1, 1)] and w.table.merge.isEnabled() and t.item(row((1, 0)), 3).font().bold()
        tick((2, 0))
        assert w.units == [(2, 0)] and w.channel == 2
        w.table._toggled = False
        t.cellClicked.emit(row((1, 1)), 4)
        assert w.units == [(1, 1)] and w.table.selected() == [(1, 1)]
        tick((1, 1), False)
        assert w.units == [] and w.table.selected() == []
        # colours: by unit number, everywhere; Palette colour goes back
        tick((1, 0))
        w.table.colorRequested.emit("#00aa00")
        assert cur.params.colors == {"0": "#00aa00"}
        mean = [i for i in w.waves.plot.plotItem.listDataItems() if i.opts["pen"].widthF() == 2.5][0]
        assert mean.opts["pen"].color().name() == "#00aa00"
        assert w.table.color_of((1, 0)).name() == "#00aa00" and w.table.color_of((2, 0)).name() == "#00aa00"
        w.table.colorRequested.emit("")
        assert cur.params.colors == {}
        # renumber: unit 0 → 5 (its label goes with it); a taken number swaps
        w.label_units("good")
        assert w.table.number.value() == 0 and w.table.renumber.isEnabled()
        before = w.out
        w.table.renumberRequested.emit(5)
        assert cur.params.edits[-1] == {"op": "renumber", "ch": "1", "cluster": 0, "to": 5}
        assert cur.params.groups["1"] == {"5": "good"}
        assert _pump(app, lambda: w.out is not before)
        assert {r["label"]: r["group"] for r in w.out.metrics if r["channel"] == 1} == {5: "good", 1: "unsorted"}
        assert w.units == [(1, 5)] and w.table.selected() == [(1, 5)]
        assert "renumbered → 5" in w.edits.list.item(w.edits.list.count() - 1).text()
        # correlograms: Auto fits a slowly firing unit (all intervals ≥ 100 ms) instead of an empty plot
        slow = np.arange(0, 20, 0.12)
        assert auto_window(slow) == 500 and auto_window(np.arange(0, 2, 0.005)) == 50
        assert "window" in w.checks.info.text() and "(auto)" in w.checks.info.text()
        bars = [i for i in w.checks.isi.plotItem.items if type(i).__name__ == "BarGraphItem"][0]
        assert bars.opts["height"].sum() > 0
        w.checks.window_box.setCurrentIndex(w.checks.window_box.findData(20))
        assert cur.params.correlogram_ms == 20 and "window 20 ms" in w.checks.info.text()
        # PCA: a click within POINT_PX of a point picks it (it was 2 % of the view)
        from nims.modlib.internal.windows.spike_curation_views import POINT_PX
        f = w.features
        px, py = f._xy(f.pool)
        vb = f.plot.plotItem.getViewBox()
        (x0, x1), _ = vb.viewRange()
        off = (POINT_PX - 2) * (x1 - x0) / vb.width()
        f.plot.clicked.emit(float(px[0] + off), float(py[0]), False)
        assert len(w.picked) == 1
    finally:
        w.close()
        mw.live.wait(5000)
        mw.dirty = False
        mw.close()


def test_chained_curation_keeps_the_labels_from_upstream():
    c = _clusters()
    sig = {ch: channel_signature(c, int(ch)) for ch in ("1", "2")}
    first = curate(c, groups={"1": {"0": "good", "1": "noise"}, "2": {"0": "mua"}}, based_on=sig)
    again = curate(first)                                 # a second Spike Curation with no edits of its own
    assert {(m["channel"], m["label"]): m["group"] for m in again.metrics} ==         {(m["channel"], m["label"]): m["group"] for m in first.metrics}
    sig2 = {ch: channel_signature(first, int(ch)) for ch in ("1", "2")}
    # its own labels go on top; "unsorted" written down clears a label from upstream
    changed = curate(first, groups={"1": {"1": "mua"}, "2": {"0": "unsorted"}}, based_on=sig2)
    assert changed.group_of(1, 0) == "good" and changed.group_of(1, 1) == "mua"
    assert changed.group_of(2, 0) == "unsorted"
    # a renumbered unit takes its upstream label along (the two units swap numbers and labels)
    swapped = curate(first, edits=[{"op": "renumber", "ch": "1", "cluster": 0, "to": 1}], based_on=sig2)
    assert swapped.group_of(1, 1) == "good" and swapped.group_of(1, 0) == "noise"
    # and the blocks after it see them
    spec = PROCESSORS["Unit Filter"]
    good = spec.run(from_dict(spec.params_cls, {"mua": False, "unsorted": False}), {"clusters": again})["clusters"]
    assert {(m["channel"], m["label"]) for m in good.metrics} == {(1, 0)}


def test_unit_filter_keeps_units_by_their_label():
    c = _clusters()
    sig = {ch: channel_signature(c, int(ch)) for ch in ("1", "2")}
    labelled = curate(c, groups={"1": {"0": "good", "1": "noise"}, "2": {"0": "mua"}}, based_on=sig)
    assert labelled.group_of(1, 0) == "good" and labelled.group_of(1, 1) == "noise"
    assert labelled.group_of(2, 1) == "unsorted" and labelled.group_of(9, 0) == "unsorted"
    spec = PROCESSORS["Unit Filter"]
    run = lambda **kw: spec.run(from_dict(spec.params_cls, kw), {"clusters": labelled})["clusters"]   # noqa: E731
    out = run()                                           # default: everything but noise
    gone = (labelled.spike_channel == 1) & (labelled.labels == 1)
    assert out.n_spikes == labelled.n_spikes - int(gone.sum())
    assert (1, 1) not in {(m["channel"], m["label"]) for m in out.metrics}
    assert out.group_of(1, 0) == "good" and out.history[-1]["removed_labels"] == ["noise"]
    np.testing.assert_array_equal(out.labels[out.spike_channel == 2], labelled.labels[labelled.spike_channel == 2])
    good = run(mua=False, unsorted=False)                 # good only
    assert {(m["channel"], m["label"]) for m in good.metrics} == {(1, 0)}
    assert set(zip(good.spike_channel.tolist(), good.labels.tolist())) == {(1, 0)}
    try:
        run(good=False, mua=False, unsorted=False)
        raise AssertionError("nothing ticked must be refused")
    except ValueError as e:
        assert "at least one" in str(e)


def test_presence_ratio_amplitude_cutoff_and_d_prime():
    from nims.modlib.internal.spike.unit_quality import amplitude_cutoff, d_prime, presence_ratio
    rng = np.random.default_rng(3)
    assert presence_ratio(np.linspace(0, 600, 500), 0, 600) == 1.0
    assert presence_ratio(rng.uniform(0, 300, 200), 0, 600) == 0.5          # fires in the first half only
    assert presence_ratio(np.zeros(0), 0, 600) == 0.0
    full = rng.normal(100, 10, 5000)
    cut = full[full > 100]                                                    # half the spikes below threshold
    assert amplitude_cutoff(full) < 0.05 < 0.3 < amplitude_cutoff(cut) <= 0.5
    assert amplitude_cutoff(full[:10]) is None
    f = np.vstack([rng.normal(0, 1, (200, 2)), rng.normal(6, 1, (200, 2))])
    lab = np.repeat([0, 1], 200)
    near = np.vstack([rng.normal(0, 1, (200, 2)), rng.normal(0.5, 1, (200, 2))])
    assert d_prime(f, lab, 0) > 5 > 1 > abs(d_prime(near, lab, 0))
    assert d_prime(f[:200], lab[:200], 0) is None                           # no other spikes
    # in the curated output, for every unit, edited channel or not
    out = curate(_clusters(), edits=[{"op": "merge", "ch": "1", "clusters": [0, 1]}],
                 based_on={"1": channel_signature(_clusters(), 1)})
    for m in out.metrics:
        assert {"presence", "amp_cutoff", "d_prime"} <= set(m)
        assert m["presence"] is not None and 0 < m["presence"] <= 1


def test_unit_table_is_not_rebuilt_for_picking_or_the_same_result():
    """Hundreds of units: ticking a unit or the same result arriving again must not rebuild the table (it was
    rebuilt cell by cell with a fit-to-contents header: seconds per tick)."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    from nims.modlib.internal.windows.spike_curation_units import UnitTable
    QApplication.instance() or QApplication([])
    out = curate(_clusters())
    t = UnitTable()
    names = {c: str(c) for c in out.channels}
    t.update_units(out.metrics, names)
    first = t.table.item(0, 3)
    t.update_units(out.metrics, names)                                 # the same result again: kept
    assert t.table.item(0, 3) is first
    t.update_units(out.metrics, names, sil={(out.metrics[0]["channel"], int(out.metrics[0]["label"])): 0.42})
    assert t.table.item(0, 3) is first                                  # a silhouette fills its cell only
    sil_col = [t.table.horizontalHeaderItem(c).text() for c in range(t.table.columnCount())].index("Silhouette")
    assert "0.42" in [t.table.item(r, sil_col).text() for r in range(t.table.rowCount())]
    got = []
    t.unitsSelected.connect(got.append)
    t.table.item(0, 0).setCheckState(Qt.Checked)
    key = t.table.item(0, 0).data(Qt.UserRole)
    assert got[-1] == [key] and t.table.item(0, 3).font().bold() and t.table.item(0, 3) is first
    t.table.item(0, 0).setCheckState(Qt.Unchecked)
    assert got[-1] == [] and not t.table.item(0, 3).font().bold()
    t.update_units(list(out.metrics), names)                            # a new result: rebuilt
    assert t.table.item(0, 3) is not first



def _bare(c):
    """The same spikes as a units table read from a file gives them: times only, no waveforms, no PCA scores."""
    n = c.n_spikes
    return dataclasses.replace(c, waveforms=np.zeros((n, 0), np.float32), features=np.zeros((n, 0)), pre=0, post=0)


def test_units_without_waveforms_curate():
    """Spike times only (the units table of an NWB file): no crash; shape values empty, shape edits skipped."""
    from nims.framework.core.warnings import collect
    c = _clusters()
    bare = _bare(c)
    n = bare.n_spikes
    assert c.has_waveforms and not bare.has_waveforms
    out = curate(bare)
    r = out.metrics[0]
    assert r["rate_hz"] > 0 and r["isi_viol"] is not None and r["snr"] is None and r["amp_cutoff"] is None
    m1 = bare.spike_channel == 1
    peaks, sig = bare.peak_index[m1], {"1": channel_signature(bare, 1)}
    edits = [{"op": "delete", "ch": "1", "peaks": [int(peaks[0])]},
             {"op": "move", "ch": "1", "peaks": [int(peaks[1])], "to": 7},
             {"op": "split", "ch": "1", "cluster": 0, "n": 2},
             {"op": "realign", "ch": "1", "peaks": [int(peaks[2])], "to": 0}]
    with collect() as warned:
        out = curate(bare, edits=edits, based_on=sig)
    assert out.n_spikes == n - 1 and out.labels[(out.spike_channel == 1) & (out.peak_index == peaks[1])][0] == 7
    assert sorted(set(out.labels[out.spike_channel == 1].tolist())) == [0, 1, 7]          # not split
    rows = [row for row in out.metrics if row["channel"] == 1]
    assert all(row["p2p"] is None and row["d_prime"] is None for row in rows)
    assert all(not (row["iso"] == row["iso"]) and not (row["lratio"] == row["lratio"]) for row in rows)  # NaN: no PCA
    assert any("2 split / re-detect / add edit(s) not applied" in m for m in warned.messages), warned.messages
    # the other spike blocks say why instead of failing inside
    times = detect(spiky_signal(seed=21), mode="Both", high=40, low=-40)
    times = dataclasses.replace(times, waveforms=np.zeros((times.n_spikes, 0), np.float32), pre=0, post=0)
    for name, inputs, params in (("Template realign", {"clusters": bare, "signal": spiky_signal(seed=21)}, {}),
                                 ("Spike Clustering", {"spikes": times}, {}),
                                 ("Spike Clustering", {"spikes": bare},                 # Run Clustering on them
                                  {"algorithm": "KMeans", "sorting_id": sorting_signature(bare)}),
                                 ("Waveform metrics", {"spikes": bare}, {}),
                                 ("Unit comparison", {"spikes": [bare]}, {})):
        spec = PROCESSORS[name]
        try:
            spec.run(from_dict(spec.params_cls, params), inputs)
            raise AssertionError(f"{name} {params} must say there are no waveforms")
        except ValueError as e:
            assert "no waveforms" in str(e), (name, e)
    kept = PROCESSORS["Spike Clustering"]                     # saved clusters are kept as they are
    out = kept.run(from_dict(kept.params_cls, {}), {"spikes": bare})["clusters"]
    np.testing.assert_array_equal(out.labels, bare.labels)
    recorded = dataclasses.replace(c, features=np.zeros((c.n_spikes, 0)))   # sorted in the recorder: waveforms, no PCA
    out = kept.run(from_dict(kept.params_cls, {}), {"spikes": recorded})["clusters"]
    assert out.features.shape == (c.n_spikes, 0)                            # no zeros that look like PCA scores
    from nims.modlib.internal.plots.silhouette_jobs import SilhouetteJobs
    assert SilhouetteJobs().request(bare, 1) == {int(k): None for k in np.unique(bare.labels[m1])}  # "–", not "…"
    det = PROCESSORS["Spike Detection"]       # saved units without waveforms on "sorting": the block keeps its window
    out = det.run(from_dict(det.params_cls, {}), {"in": spiky_signal(seed=21), "sorting": bare})["spikes"]
    assert out.pre + out.post > 0
    text = dataclasses.replace(bare, spike_channel=np.where(bare.spike_channel == 1, "E1", "E2").astype(object),
                               channels=["E1", "E2"])
    assert text.counts() == {"E1": int(m1.sum()), "E2": int((~m1).sum())}               # text channel ids


def test_units_without_waveforms_windows():
    """The Curation window works on times only (strip dots, Pick all, ◀ ▶; shape buttons off); the waveform
    views say there is nothing to draw instead of a display error."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    from nims.framework.gui.main_window.window import MainWindow
    app = QApplication.instance() or QApplication([])
    bare = _bare(_clusters())
    signal = spiky_signal(seed=21)
    mw = MainWindow()
    g: Graph = mw.graph
    d = g.add_node(DataNode())
    d.data = bare
    s = g.add_node(DataNode())
    s.data = signal
    cur = g.add_node(ProcessorNode("Spike Curation"))
    g.connect(d, "out", cur, "clusters")
    g.connect(s, "out", cur, "signal")
    views = {}
    for name in ("Spike waveform view", "Cluster view", "Probe spike view", "Spike Clustering"):
        views[name] = g.add_node(ProcessorNode(name))
        g.connect(d, "out", views[name], next(iter(views[name].inputs())))
    w = mw.open_viewer(cur)
    opened = []
    try:
        assert _pump(app, lambda: w.out is not None), w._status.text()
        t = w.table.table
        row = next(i for i in range(t.rowCount()) if (w.table._row_key(i) or (None,))[0] == 1)
        key = w.table._row_key(row)
        t.item(row, 0).setCheckState(Qt.Checked)
        assert w.units == [key] and "no waveforms" in w.waves.info.text()
        assert not w.table.split.isEnabled() and not w.strip.add_mode.isEnabled()
        w.pick_all()
        n_unit = int(((bare.spike_channel == 1) & (bare.labels == key[1])).sum())
        assert len(w.picked) == n_unit                                     # Pick all works without waveforms
        assert w.delete_btn.isEnabled() and not w.redetect_btn.isEnabled()  # signal connected, still nothing to re-cut
        w.clear_picked()
        w.step_spike(-1)                       # from the last picked spike (the unit's last): the one before it
        assert len(w.picked) == 1                                          # ◀ Spike ▶ too
        assert "dots at the spike times" in w.strip.info.text() or "spikes in view" not in w.strip.info.text()
        before = w.picked.copy()
        w.waves._click(0.0, 0.0, False)                                   # the empty waveform plot: no effect
        w.waves._gesture("line", (0.0, 0.0), (1.0, 1.0), False)
        np.testing.assert_array_equal(w.picked, before)
        w.redetect_picked()                                               # the R key: says why
        assert "no waveforms" in w._status.text()
        for name, node in views.items():
            v = mw.open_viewer(node)
            opened.append(v)
            assert _pump(app, lambda: "no waveforms" in v._status.text()), (name, v._status.text())
            assert "error" not in v._status.text(), (name, v._status.text())
            if name == "Spike Clustering":
                assert not v.tabs.isVisible()                             # nothing old, no Run Clustering
    finally:
        for v in opened:
            v.close()
        w.close()
        mw.live.wait(5000)
        mw.dirty = False
        mw.close()


def test_realign_follows_the_shape_not_a_nearer_peak():
    """An uneven spike shape at known places; the peaks given are off by up to 6 samples."""
    from nims.modlib.internal.spike.realign import realign_peaks
    pre, post = 10, 20
    k = np.arange(-pre, post)
    shape = -60 * np.exp(-(k / 2.0) ** 2) + 100 * np.exp(-((k - 9) / 4.0) ** 2)     # a trough, then a larger hump
    true = np.array([200, 500, 800, 1100])
    row = np.random.default_rng(0).normal(0, 1, 1400)
    for p in true:
        row[p - pre:p + post] += shape
    np.testing.assert_array_equal(realign_peaks(row, true + [6, -5, 3, 0], shape, pre, post, 8), true)
