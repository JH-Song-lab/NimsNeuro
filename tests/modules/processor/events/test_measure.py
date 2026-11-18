"""Measure block: values at cursors, and its editor window."""
import dataclasses
import os
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import numpy as np
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QApplication

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.warnings import collect
from nims.framework.datatype import EpochedData
from nims.framework.graph import model as M
from nims.framework.graph.engine import Engine

APP = QApplication.instance() or QApplication([])
load_plugins()

from nims.framework.gui.main_window import MainWindow  # noqa: E402  (needs the QApplication)
from nims.framework.gui.views import load_views  # noqa: E402

load_views()
FS = 1000.0


def run(name, inputs, **params):
    spec = PROCESSORS[name]
    return spec.run(spec.params_cls(**params), inputs)


def expect_error(fn, *fragments):
    try:
        fn()
    except ValueError as e:
        for f in fragments:
            assert f in str(e), (f, str(e))
        return
    raise AssertionError("ValueError expected")


def pump(cond=lambda: False, timeout=5.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        APP.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    APP.processEvents()
    return bool(cond())


def bump_epochs(n_ch=2, fs=FS):
    """6 epochs (-0.2 … 0.6 s): label "a" has a +5 Gaussian bump at 0.1 s, "b" a -3 bump at 0.3 s."""
    t = np.arange(int(0.8 * fs)) / fs - 0.2
    a = 5 * np.exp(-((t - 0.1) / 0.02) ** 2)
    b = -3 * np.exp(-((t - 0.3) / 0.03) ** 2)
    data = np.zeros((6, n_ch, len(t)))
    labels = ["a", "b", "a", "b", "a", "b"]
    for e, lab in enumerate(labels):
        data[e, :, :] = (a if lab == "a" else b) * (1 + 0.1 * e)  # epochs differ a little
        data[e, 1, :] *= 2  # channel 2 = twice channel 1
    return EpochedData(data=data.astype(np.float32), fs=fs, channels=[1, 2], t_pre=0.2,
                       epoch_onsets=np.arange(6) * 2.0 + 1.0, epoch_labels=labels, bad_channels=[])


# --- Measure ----------------------------------------------------------------------------------------
def test_measure_values():
    E = bump_epochs()
    t = E.epoch_time()
    df = run("Measure", {"epochs": E, "signal": None}, start=0.0, end=0.2, m_area=True, m_rms=True)["out"].df
    assert len(df) == 12 and list(df.columns[:5]) == ["channel", "name", "epoch", "label", "onset_s"]
    r = df[(df.channel == 1) & (df.epoch == 1)].iloc[0]
    w = (t >= 0) & (t <= 0.2 + 1e-12)
    y = E.data[0, 0].astype(np.float64)[w]
    assert np.isclose(r.peak, 5.0, atol=1e-4) and np.isclose(r.peak_latency_s, 0.1)
    assert np.isclose(r["mean"], y.mean()) and np.isclose(r.area, np.trapezoid(y, t[w]))
    assert np.isclose(r.area, 5 * 0.02 * np.sqrt(np.pi), rtol=1e-3)  # integral of the Gaussian bump
    assert np.isclose(r.rms, np.sqrt((y ** 2).mean())) and r.label == "a" and r.onset_s == 1.0
    assert np.isclose(df[(df.channel == 2) & (df.epoch == 1)].iloc[0].peak, 10.0, atol=1e-3)
    # min / abs polarity on the "b" epochs, label average rows
    df = run("Measure", {"epochs": E, "signal": None}, start=0.2, end=0.5, polarity="min",
             rows="label average")["out"].df
    assert len(df) == 4 and set(df.label) == {"a", "b"} and set(df.epochs) == {3}
    rb = df[(df.channel == 1) & (df.label == "b")].iloc[0]
    avg_b = E.data[[1, 3, 5], 0].astype(np.float64).mean(axis=0)
    assert np.isclose(rb.peak, avg_b.min(), atol=1e-6) and np.isclose(rb.peak_latency_s, 0.3)
    absr = run("Measure", {"epochs": E, "signal": None}, start=0.2, end=0.5, polarity="abs")["out"].df
    assert absr.iloc[1].peak < 0  # "abs" keeps the sign
    # signal input: time from the data start; bad channels skipped
    avg = run("Epoch average", {"in": E}, labels="a")["out"]
    avg.bad_channels = [2]
    df = run("Measure", {"epochs": None, "signal": avg}, start=0.25, end=0.35, m_mean=False)["out"].df
    assert list(df.channel) == [1] and np.isclose(df.iloc[0].peak_latency_s, 0.3)  # 0.1 s after onset
    assert "mean" not in df.columns
    with collect() as wmsg:
        run("Measure", {"epochs": E, "signal": None}, start=0.5, end=0.9)
    assert any("clipped" in m for m in wmsg.messages)
    expect_error(lambda: run("Measure", {"epochs": E, "signal": avg}), "not both")
    expect_error(lambda: run("Measure", {"epochs": None, "signal": None}), "connect epochs")
    expect_error(lambda: run("Measure", {"epochs": E, "signal": None}, start=1.0, end=2.0), "outside the data")
    expect_error(lambda: run("Measure", {"epochs": E, "signal": None}, start=0.2, end=0.1), "must be after")
    expect_error(lambda: run("Measure", {"epochs": E, "signal": None}, m_peak=False, m_latency=False,
                             m_mean=False), "no measurement")
    spec = PROCESSORS["Measure"]
    assert spec.describe(spec.params_cls(start=0.1, end=0.25, polarity="min")) == [
        ("Window", "0.1 – 0.25 s"), ("Measure", "peak (min), latency, mean"), ("Rows", "each epoch")]
    from nims.framework.core.params import describe as fields
    assert all(f.hidden for f in fields(spec.params_cls)) and spec.window == "Measure"


# --- Measure editor window ------------------------------------------------------------------------------
def test_measure_window():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ep.npz")
        bump_epochs().save(path)
        w = MainWindow()
        w.resize(1200, 800)
        w.show()
        w.add_data_files([path], QPointF(0, 0))
        data = next(n for n in w.graph.nodes.values() if isinstance(n, M.DataNode))
        node = w.add_processor("Measure", QPointF(200, 0))
        w.graph.connect(data, "out", node, "epochs")
        assert w._has_editor_window(node)
        panel = w.scene.node_items[node.id].param_panel
        assert panel.edit_button is not None and not panel.editors and "0 – 0.1 s" in panel.summary.text()
        w.on_double_click(node)
        win = w._viewer_windows[node.id]
        try:
            assert pump(lambda: win.input is not None and len(win.wave) == 800)
            assert win.label_combo.count() == 3 and win.rows_combo.isVisible()
            win.label_combo.setCurrentIndex(1)  # average of "a"
            assert np.isclose(win.wave.max(), 5 * 1.2)  # epochs 1, 3, 5 of "a": ×1.0, 1.2, 1.4
            assert "peak (max)" in win.preview.text() and "6" in win.preview.text()
            win.set_window(0.05, 0.15)
            assert (node.params.start, node.params.end) == (0.05, 0.15)
            assert win.region.getRegion() == (0.05, 0.15)
            vals = win.preview_values()
            assert np.isclose(vals["peak"], 6.0, atol=1e-3) and np.isclose(vals["peak_latency_s"], 0.1)
            # dragging the cursors: numbers follow while dragging, the block when the drag ends
            before = win.preview.text()
            win.region.setRegion((0.2, 0.45))
            assert np.isclose(win.start_spin.value(), 0.2) and node.params.start == 0.05
            assert win.preview.text() != before and "0.2 s" in win.preview.text()  # latency at the window start
            win.region.sigRegionChangeFinished.emit(win.region)
            assert pump(lambda: node.params.start == 0.2 and node.params.end == 0.45)
            win.label_combo.setCurrentIndex(2)  # "b"
            win.checks["m_area"].setChecked(True)
            win.polarity.setCurrentText("min")
            assert node.params.m_area and node.params.polarity == "min"
            assert "area" in win.preview.text() and "-3.9" in win.preview.text()  # avg of b: -3 × 1.3
            win.end_spin.setValue(0.1)  # typed an end before the start: the start moves along
            assert node.params.end == 0.1 and node.params.start < 0.1
            win.rows_combo.setCurrentText("label average")
            assert node.params.rows == "label average"
            for key in ("m_peak", "m_latency", "m_mean", "m_area"):
                win.checks[key].setChecked(False)
            assert "Tick at least one" in win.preview.text()
            win.checks["m_rms"].setChecked(True)
            win.set_window(0.0, 0.6)
            pump(timeout=0.2)
            assert "RMS" in panel.summary.text() and "label average" in panel.summary.text()
            # edited elsewhere -> the window follows
            node.set_params(dataclasses.replace(node.params, start=0.3, end=0.4))
            assert pump(lambda: np.isclose(win.start_spin.value(), 0.3))
            assert win.region.getRegion() == (0.3, 0.4)
            # the block computes the table in the pipeline
            ram = w.graph.add_node(M.SinkNode("ram"))
            w.graph.connect(node, "out", ram, "in")
            assert Engine(log=lambda *_: None).run(w.graph, [ram]) == []
            assert list(ram.result.df.columns) == ["channel", "name", "label", "epochs", "rms"]
        finally:
            win.close()
            w.dirty = False
            w.live.wait(5000)
            w.close()
            pump(timeout=0.05)
