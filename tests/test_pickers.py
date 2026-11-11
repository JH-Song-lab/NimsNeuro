"""Conditional parameters (param(show=...)) and picked parameters (param(pick=...)): the inline block
editors, the parameter dialog and the "Settings form" / ICA editor windows (offscreen GUI)."""
import dataclasses
import os
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QApplication

from nims.core import load_plugins
from nims.core import params as P
from nims.core.registry import PROCESSORS
from nims.data import ClusterData, EpochedData, EventData, SignalData
from nims.graph import model as M

APP = QApplication.instance() or QApplication([])
load_plugins()

from nims.gui.dialogs import ParamDialog  # noqa: E402
from nims.gui.main_window import MainWindow  # noqa: E402

FS = 1000.0


def pump(cond=lambda: False, timeout=5.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        APP.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    APP.processEvents()
    return bool(cond())


def recording(n=5000):
    """4 channels; channel 4 ("TTL") has two 5 V pulses at 1 s and 3 s; 3 stored events."""
    rng = np.random.default_rng(0)
    data = rng.normal(size=(4, n)).astype(np.float32)
    data[3] = 0
    data[3, 1000:1050] = 5
    data[3, 3000:3050] = 5
    return SignalData(data=data, fs=FS, channels=[1, 2, 3, 4], channel_names=["", "", "", "TTL"],
                      event_times=np.array([0.5, 1.5, 2.5]), event_labels=["DIN1", "stim ch5", "DIN1"])


def _window():
    w = MainWindow()
    w.resize(1200, 800)
    w.show()
    return w


def _data(w, obj, pos=QPointF(0, 0)):
    node = w.graph.add_node(M.DataNode())
    node.data = obj
    node.pos = (pos.x(), pos.y())
    return node


def _close(w, *windows):
    for x in windows:
        x.close()
    w.dirty = False
    w.live.wait(5000)
    w.close()
    pump(timeout=0.05)


def _visible(panel) -> list[str]:
    return [n for n, e in panel.editors.items() if e.isVisibleTo(panel)]


# --- API ----------------------------------------------------------------------------------------------
def test_show_condition_api():
    p = PROCESSORS["Events"].params_cls(source="Periodic")
    f = {f.name: f for f in P.describe(type(p))}
    assert f["interval"].shown(p) and not f["times"].shown(p) and f["source"].shown(p)
    two = lambda q, ports: "events" in ports  # noqa: E731
    assert P.shown(two, p, {"in", "events"}) and not P.shown(two, p, {"in"})
    assert P.shown(two, p, None)  # connections unknown: shown
    assert P.shown(lambda q: 1 / 0, p)  # a failing condition shows the parameter
    pick = f["only"].pick
    assert pick.kind == "many" and pick.split("DIN1; stim ch5,") == ["DIN1", "stim ch5"]
    assert pick.text("") == "all" and P.Pick.join(["a", "b"]) == "a, b"
    x = recording()
    assert pick.choices({"in": x}, p) == [("DIN1", "DIN1  (2)"), ("stim ch5", "stim ch5  (1)")]
    assert pick.choices({}, p) == []
    ch = f["channel"].pick.choices({"in": x}, p)
    assert ch[3] == ("4", "4 (TTL)") and len(ch) == 4
    # Old workspaces: the stored text format is unchanged
    old = P.from_dict(type(p), {"source": "Manual", "times": "1.5, 10:stim", "only": "DIN1"})
    assert old.times == "1.5, 10:stim" and old.only == "DIN1"


# --- inline block editors -------------------------------------------------------------------------------
def test_param_panel_shows_only_settings_of_the_source():
    w = _window()
    try:
        d = _data(w, recording())
        ev = w.add_processor("Events", QPointF(250, 0))
        w.graph.connect(d, "out", ev, "in")
        item = w.scene.node_items[ev.id]
        panel = item.param_panel
        assert _visible(panel) == ["source", "times", "label", "relative"] and not panel.more.isVisibleTo(panel)
        assert panel.editors["times"].full_text().startswith("add times")
        h_manual = item.boundingRect().height()
        panel.editors["source"].setCurrentText("Periodic")  # combo: committed at once, rows follow
        assert ev.params.source == "Periodic"
        pump(timeout=0.1)
        assert _visible(panel) == ["source", "interval", "start", "end"]
        assert panel.more.isVisibleTo(panel) and panel.more.text() == "▾ 2 more" and panel.hidden_count == 2
        panel.more.click()
        assert _visible(panel) == ["source", "interval", "start", "end", "label", "relative"]
        assert panel.more.text() == "▴ fewer"
        panel.more.click()
        panel.editors["source"].setCurrentText("From recording")
        pump(timeout=0.1)
        assert _visible(panel) == ["source", "only"] and not panel.more.isVisibleTo(panel)
        assert panel.hidden_count == 0 and item.boundingRect().height() < h_manual  # the block shrank
        assert panel.editors["only"].full_text().startswith("all")
        # changed elsewhere (window, undo): the rows follow too
        ev.set_params(dataclasses.replace(ev.params, source="Threshold", channel="4"))
        pump(timeout=0.1)
        assert _visible(panel) == ["source", "channel", "threshold", "edge"]
        assert panel.editors["channel"].full_text().startswith("4")
        # the threshold: "auto" or a number (anything else is refused)
        thr = panel.editors["threshold"]
        thr.setEditText("2.5")
        thr.lineEdit().editingFinished.emit()
        assert ev.params.threshold == "2.5"
        thr.setEditText("abc")
        thr.lineEdit().editingFinished.emit()
        assert ev.params.threshold == "2.5" and thr.currentText() == "2.5"
        # a ▾ value opens the editor window
        panel.editors["channel"].click()
        assert ev.id in w._viewer_windows
        win = w._viewer_windows[ev.id]
        _close(w, win)
    except Exception:
        _close(w)
        raise


def test_param_panel_rows_follow_connections():
    w = _window()
    try:
        d = _data(w, recording())
        ep = w.add_processor("Epochs", QPointF(250, 0))
        w.graph.connect(d, "out", ep, "in")
        panel = w.scene.node_items[ep.id].param_panel
        assert _visible(panel) == ["reject_bad", "length", "step"]  # fixed windows without events
        ev = w.add_processor("Events", QPointF(250, 200))
        w.graph.connect(ev, "out", ep, "events")
        pump(timeout=0.1)
        assert _visible(panel) == ["before", "after", "labels", "baseline"] and panel.hidden_count == 1
        w.graph.disconnect(w.graph.input_link(ep, "events"))
        pump(timeout=0.1)
        assert _visible(panel) == ["reject_bad", "length", "step"]
    finally:
        _close(w)


def test_param_dialog_conditional_rows():
    w = _window()
    try:
        ev = w.add_processor("Events", QPointF(250, 0))
        ev.set_params(dataclasses.replace(ev.params, interval=2.5, times="1, 2:stim"))
        dlg = ParamDialog(ev, w)
        assert dlg.row_visible("times") and not dlg.row_visible("interval")
        dlg.editors["source"].setCurrentText("Periodic")  # not yet applied to the block
        assert dlg.row_visible("interval") and dlg.row_visible("end") and not dlg.row_visible("times")
        assert ev.params.source == "Manual"
        dlg.editors["interval"].setValue(4.0)
        new = dlg.result_params()
        assert new.source == "Periodic" and new.interval == 4.0 and new.times == "1, 2:stim"  # hidden rows kept
        # picked lists are read-only here (chosen in the editor window), files get Browse…
        assert not dlg.editors["only"].isEnabled() and dlg.editors["path"].isEnabled()
        dlg.editors["source"].setCurrentText("File")
        assert dlg.row_visible("path") and not dlg.row_visible("interval")
        dlg._defaults()
        assert dlg.row_visible("times")
        dlg.close()
        # a block with a show condition on another parameter
        ln = w.add_processor("Line noise removal", QPointF(250, 200))
        dlg = ParamDialog(ln, w)
        assert dlg.row_visible("window_s") and not dlg.row_visible("q")
        dlg.editors["method"].setCurrentIndex(1)
        assert dlg.row_visible("q") and not dlg.row_visible("window_s") and not dlg.row_visible("drift")
        dlg.close()
    finally:
        _close(w)


# --- Events editor window --------------------------------------------------------------------------------
def test_events_window_pickers():
    w = _window()
    win = None
    try:
        d = _data(w, recording())
        ev = w.add_processor("Events", QPointF(250, 0))
        w.graph.connect(d, "out", ev, "in")
        assert w._has_editor_window(ev)
        w.on_double_click(ev)
        win = w._viewer_windows[ev.id]
        assert type(win).__name__ == "SettingsFormWindow"
        assert pump(lambda: win.has_inputs)
        # Manual: a table of times, + Add
        assert win.row_visible("times") and not win.row_visible("channel")
        times = win.controls["times"]
        times.add_row(1.5)
        assert ev.params.times == "1.5"
        times.add_row(3.0, "stim")
        assert ev.params.times == "1.5, 3:stim"
        times.add_row()  # next time continues the spacing
        assert ev.params.times == "1.5, 3:stim, 4.5"
        times.table.item(2, 1).setText("tone, loud")  # separators cannot sneak into a label
        assert ev.params.times == "1.5, 3:stim, 4.5:tone loud"
        times.table.selectRow(0)
        times.remove_rows()
        assert ev.params.times == "3:stim, 4.5:tone loud"
        assert pump(lambda: "events 2" in win.result_text())
        # edited elsewhere: the table follows
        ev.set_params(dataclasses.replace(ev.params, times="0.5:a"))
        assert times.rows() == [("0.5", "a")]

        # Threshold: the channel from the input's channels
        win.controls["source"].setCurrentText("Threshold")
        assert ev.params.source == "Threshold"
        assert win.row_visible("channel") and win.row_visible("threshold") and not win.row_visible("times")
        combo = win.controls["channel"].combo
        assert [combo.itemText(i) for i in range(combo.count())] == ["(choose)", "1", "2", "3", "4 (TTL)"]
        win.controls["channel"].choose("4")
        assert ev.params.channel == "4"
        assert pump(lambda: "events 2" in win.result_text() and "1.000–3.000" in win.result_text())
        thr = win.controls["threshold"]
        assert thr.auto.isChecked() and not thr.spin.isEnabled()
        thr.auto.setChecked(False)
        thr.spin.setValue(2.5)
        assert ev.params.threshold == "2.5"
        thr.auto.setChecked(True)
        assert ev.params.threshold == "auto"

        # From recording: the labels present, ticked in a list
        win.controls["source"].setCurrentText("From recording")
        only = win.controls["only"]
        assert [only.list.item(i).data(Qt.UserRole) for i in range(only.list.count())] == ["DIN1", "stim ch5"]
        assert only.all_box.isChecked() and not only.list.isEnabled() and ev.params.only == ""
        only.all_box.setChecked(False)  # every label ticked: untick what is not wanted
        assert ev.params.only == "DIN1, stim ch5"
        only.list.setCurrentRow(1)
        only.list.item(1).setCheckState(Qt.Unchecked)
        assert ev.params.only == "DIN1"
        assert pump(lambda: "events 2" in win.result_text())
        pump(timeout=0.3)  # the Live refresh after the change keeps the ticks and the current row
        assert only.checked() == ["DIN1"] and only.list.currentRow() == 1
        only.tick([])  # nothing ticked = all
        assert ev.params.only == "" and only.all_box.isChecked()
        # a stored label that is not in the recording is shown (in red), not lost
        ev.set_params(dataclasses.replace(ev.params, only="DIN9"))
        assert only.list.count() == 3 and only.list.item(2).data(Qt.UserRole) == "DIN9"
        assert only.checked() == ["DIN9"]

        # File: Browse… (the path box)
        win.controls["source"].setCurrentText("File")
        assert win.row_visible("path") and not win.row_visible("only")
        assert win.controls["path"].browse.text() == "Browse…"
    finally:
        _close(w, *([win] if win else []))


# --- PSTH / Condition difference / Epochs-family windows --------------------------------------------
def test_psth_window_units_and_labels():
    w = _window()
    win = None
    try:
        t = np.array([1.01, 1.02, 2.01, 2.02, 3.01, 3.02, 5.0])
        cl = ClusterData(fs=FS, channels=[4, 7], spike_channel=np.array([4, 4, 4, 4, 4, 7, 7]),
                         peak_index=np.round(t * FS).astype(np.int64), waveforms=np.zeros((7, 4)),
                         labels=np.array([0, 1, 0, 1, 0, 0, 0]))
        s = _data(w, cl)
        e = _data(w, EventData(times=[1.0, 2.0, 3.0], labels=["stim", "tone", "stim"]), QPointF(0, 150))
        ps = w.add_processor("PSTH", QPointF(250, 0))
        w.graph.connect(s, "out", ps, "spikes")
        w.graph.connect(e, "out", ps, "events")
        panel = w.scene.node_items[ps.id].param_panel
        assert panel.editors["units"].full_text() == "all" and panel.editors["labels"].full_text() == "all"
        w.on_double_click(ps)
        win = w._viewer_windows[ps.id]
        assert pump(lambda: win.controls["units"].list.count() == 3)
        units = win.controls["units"]
        assert [units.list.item(i).data(Qt.UserRole) for i in range(3)] == ["4/0", "4/1", "7/0"]
        assert "spikes" in units.list.item(0).text()
        units.tick(["4/1", "7/0"])
        assert ps.params.units == "4/1, 7/0"
        labels = win.controls["labels"]
        assert [labels.list.item(i).text() for i in range(labels.list.count())] == ["stim  (2)", "tone  (1)"]
        labels.tick(["tone"])
        assert ps.params.labels == "tone"
        assert pump(lambda: "table" in win.result_text() and getattr(win.view, "units", None) == ["4/1", "7/0"],
                    5)
        # per channel: the unit list follows the setting, the ticked ones that no longer exist stay visible
        win.controls["unit_mode"].setCurrentText("per channel")
        assert ps.params.unit_mode == "per channel"
        names = [units.list.item(i).data(Qt.UserRole) for i in range(units.list.count())]
        assert names[:2] == ["4", "7"] and set(names[2:]) == {"4/1", "7/0"}
        assert pump(lambda: "unknown unit" in win.result_text())  # the block says so
        units.tick(["4"])
        assert ps.params.units == "4"
        assert panel.editors["units"].full_text().startswith("4")
    finally:
        _close(w, *([win] if win else []))


def test_condition_difference_and_epoch_label_windows():
    w = _window()
    wins = []
    try:
        labels = ["deviant", "standard", "deviant", "standard", "tone2"]
        ep = EpochedData(data=np.random.default_rng(1).normal(size=(5, 2, 100)).astype(np.float32), fs=FS,
                         channels=[1, 2], t_pre=0.02, epoch_onsets=np.arange(5) + 1.0, epoch_labels=labels)
        d = _data(w, ep)
        cd = w.add_processor("Condition difference", QPointF(250, 0))
        w.graph.connect(d, "out", cd, "in")
        w.on_double_click(cd)
        win = w._viewer_windows[cd.id]
        wins.append(win)
        a, b = win.controls["label_a"], win.controls["label_b"]
        assert pump(lambda: a.list.count() == 3)
        assert a.all_box is None and a.checked() == []
        assert pump(lambda: "condition A" in win.result_text())  # nothing chosen yet: the block explains
        a.tick(["deviant"])
        b.tick(["standard", "tone2"])  # pooled
        assert cd.params.label_a == "deviant" and cd.params.label_b == "standard, tone2"
        assert pump(lambda: "Continuous" in win.result_text())
        for name, port in (("Epoch average", "in"), ("Epoch time-frequency", "in")):
            node = w.add_processor(name, QPointF(250, 200))
            w.graph.connect(d, "out", node, port)
            w.on_double_click(node)
            ew = w._viewer_windows[node.id]
            wins.append(ew)
            lab = ew.controls["labels"]
            assert pump(lambda: lab.list.count() == 3)
            lab.all_box.setChecked(False)
            lab.list.item(0).setCheckState(Qt.Unchecked)
            assert node.params.labels == "standard, tone2"
        # Epochs: labels of the events input; Stim artifact: of the events (or the recording)
        s = _data(w, recording(), QPointF(0, 300))
        e = _data(w, EventData(times=[1.0, 2.0], labels=["stim", "tone"]), QPointF(0, 400))
        for name in ("Epochs", "Stim artifact removal"):
            node = w.add_processor(name, QPointF(250, 300))
            w.graph.connect(s, "out", node, "in")
            w.on_double_click(node)
            ew = w._viewer_windows[node.id]
            wins.append(ew)
            lab = ew.controls["labels"]
            if name == "Stim artifact removal":  # no events connected: the recording's own events
                assert pump(lambda: lab.list.count() == 2)
                assert lab.list.item(0).data(Qt.UserRole) == "DIN1"
            else:
                assert not ew.row_visible("labels") and ew.row_visible("length")
            w.graph.connect(e, "out", node, "events")
            assert pump(lambda: [lab.list.item(i).data(Qt.UserRole) for i in range(lab.list.count())]
                        == ["stim", "tone"])
            assert ew.row_visible("labels")
            lab.tick(["stim"])
            assert node.params.labels == "stim"
    finally:
        _close(w, *wins)


# --- ICA ------------------------------------------------------------------------------------------------
def test_ica_window_components():
    w = _window()
    win = None
    try:
        d = _data(w, recording())
        ica = w.add_processor("ICA artifact removal", QPointF(250, 0))
        w.graph.connect(d, "out", ica, "in")
        panel = w.scene.node_items[ica.id].param_panel
        assert panel.editors["remove"].full_text().startswith("none")
        assert "threshold" not in _visible(panel)  # only with a reference channel
        w.on_double_click(ica)
        win = w._viewer_windows[ica.id]
        assert type(win).__name__ == "IcaWindow"
        table = win.components
        assert pump(lambda: win.sources is not None and table.table.rowCount() == 4, 30)
        assert [table.table.item(r, 0).text() for r in range(4)] == ["IC1", "IC2", "IC3", "IC4"]
        assert table.table.item(0, 1).data(Qt.DecorationRole) is not None  # preview of each component
        assert table.table.item(0, 2).text() == "–"  # no reference channel yet
        assert not win.row_visible("threshold")
        assert win.row_visible("classify") and not win.row_visible("iclabel_remove")  # ICLabel settings: when on
        # the reference channel from the input's channels: correlations appear, IC4 = the TTL pulses
        ref = win.controls["ref_channel"]
        assert ref.combo.itemText(4) == "4 (TTL)"
        ref.choose("4")
        assert ica.params.ref_channel == "4" and win.row_visible("threshold")
        assert pump(lambda: table.table.item(3, 2).text() == "+1.00", 30)
        assert "automatically" in table.table.item(3, 4).text() and table.table.item(0, 4).text() == ""
        assert table.table.item(3, 3).text() == "–"  # ICLabel off
        # tick components to remove; the stored text is unchanged ("1, 3")
        table.table.setCurrentCell(2, 0)
        table.tick([1, 3])
        assert ica.params.remove == "1, 3"
        assert panel.editors["remove"].full_text().startswith("IC1, IC3")
        assert pump(lambda: win.sources is not None and table.table.item(3, 2).text() == "+1.00", 30)
        pump(timeout=0.3)
        assert table.table.currentRow() == 2  # selection kept after the refresh
        assert [table.table.item(r, 0).checkState() == Qt.Checked for r in range(4)] == [True, False, True, False]
        assert win.plot_title.text().startswith("IC3")
        table.untick_all()
        assert ica.params.remove == ""
    finally:
        _close(w, *([win] if win else []))


def test_ica_window_iclabel_column():
    try:
        import mne_icalabel  # noqa: F401  (optional package)
    except ImportError:
        print("    skipped: mne-icalabel not installed")
        return
    from test_preprocess import _eeg_with_blinks
    w = _window()
    win = None
    try:
        x, _ = _eeg_with_blinks()
        d = _data(w, x)
        ica = w.add_processor("ICA artifact removal", QPointF(250, 0))
        w.graph.connect(d, "out", ica, "in")
        w.on_double_click(ica)
        win = w._viewer_windows[ica.id]
        table = win.components
        assert pump(lambda: win.sources is not None and table.table.rowCount() == 20, 60)
        win.set_field("n_components", 19)
        win.set_field("classify", "ICLabel (scalp EEG)")
        assert win.row_visible("iclabel_remove") and win.row_visible("iclabel_threshold")
        assert "labels" in ica.outputs()
        win.set_field("iclabel_remove", ["Eye"])
        assert ica.params.iclabel_remove == "Eye"
        texts = lambda c: [table.table.item(r, c).text() for r in range(table.table.rowCount())]  # noqa: E731
        assert pump(lambda: table.table.rowCount() == 19 and any(t.startswith("Eye") for t in texts(3)), 120)
        r = next(i for i, t in enumerate(texts(3)) if t.startswith("Eye"))
        assert "removed" in texts(4)[r] and sum("removed" in t for t in texts(4)) == 1
    finally:
        _close(w, *([win] if win else []))


def test_rereference_exclude_from_a_check_list():
    w = _window()
    win = None
    try:
        d = _data(w, recording())
        rr = w.add_processor("Re-reference", QPointF(250, 0))
        w.graph.connect(d, "out", rr, "in")
        assert w.scene.node_items[rr.id].param_panel.editors["exclude"].full_text().startswith("none")
        w.on_double_click(rr)
        win = w._viewer_windows[rr.id]
        ex = win.controls["exclude"]
        assert pump(lambda: ex.list.count() == 4) and ex.list.item(3).text() == "4 (TTL)"
        ex.tick(["1", "4"])
        assert rr.params.exclude == "1, 4" and P.parse_id_list(rr.params.exclude) == [1, 4]
        assert pump(lambda: "Continuous" in win.result_text())
    finally:
        _close(w, *([win] if win else []))
