"""Editor windows of the Events, PSTH and Condition difference / epoch-label blocks: what is picked in the
window becomes the block's settings (offscreen)."""
import dataclasses
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QApplication

from nims.framework.core import load_plugins
from nims.framework.datatype import ClusterData, EpochedData, EventData, SignalData
from nims.framework.graph import model as M

APP = QApplication.instance() or QApplication([])
load_plugins()
from nims.framework.gui.main_window import MainWindow  # noqa: E402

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
