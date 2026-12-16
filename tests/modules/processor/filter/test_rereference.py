"""Re-reference: bad channels left out, exclusion picked from a check list."""
import time

import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.datatype import EventData, SignalData
from nims.framework.datatype.annotations import annotate

load_plugins()


def run(name, x, **params):
    spec = PROCESSORS[name]
    return spec.run(spec.params_cls(**params), {"in": x})["out"]


def noise(n_ch=4, seconds=2.0, fs=2000.0, seed=0, t0=0.0, sd=5.0):
    rng = np.random.default_rng(seed)
    data = rng.normal(0, sd, size=(n_ch, int(fs * seconds))).astype(np.float32)
    return SignalData(data=data, fs=fs, channels=list(range(1, n_ch + 1)), t0=t0)


# --- Artifact rejection: automatic detection ---------------------------------------------------------------
FS_NOISE = 2000.0


# --- Re-reference respects bad channels --------------------------------------------------------
def test_rereference_excludes_bad_channels():
    x = noise(n_ch=5, seconds=0.5, fs=FS_NOISE, seed=5)
    x.data[2] += 1000.0                                    # a broken channel would dominate the CAR
    d = x.data.astype(np.float64)
    marked = annotate(x, channels=[3])
    car = run("Re-reference", marked)
    np.testing.assert_allclose(car.data, d - d[[0, 1, 3, 4]].mean(axis=0, keepdims=True), atol=1e-3)
    assert car.bad_channels == [3] and car.history[-1]["excluded_bad_channels"] == [3]
    np.testing.assert_allclose(car.data, run("Re-reference", x, exclude="3").data, atol=1e-4)
    cmr = run("Re-reference", marked, method="CMR (median)", exclude="1")
    np.testing.assert_allclose(cmr.data, d - np.median(d[[1, 3, 4]], axis=0, keepdims=True), atol=1e-3)
    # without marks: unchanged behaviour, no extra history key
    plain = run("Re-reference", x)
    np.testing.assert_allclose(plain.data, d - d.mean(axis=0, keepdims=True), atol=1e-3)
    assert "excluded_bad_channels" not in plain.history[-1]
    try:
        run("Re-reference", annotate(x, channels=[1, 2, 3]), exclude="4, 5")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError when every channel is excluded")
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import numpy as np
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QApplication

from nims.framework.core import load_plugins
from nims.framework.core import params as P
from nims.framework.core.registry import PROCESSORS
from nims.framework.datatype import SignalData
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
                      events=EventData(np.array([0.5, 1.5, 2.5]), labels=["DIN1", "stim ch5", "DIN1"]))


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


# --- a long signal still in its file (large recordings) -----------------------------------------------------
def test_rereferencing_a_signal_in_its_file_equals_the_whole_computation_bit_for_bit():
    from nims.framework.datatype.lazy import ComputedArray
    from tests.helpers.in_file import in_file
    x = annotate(noise(n_ch=6, seconds=5.0), channels=[3])
    for method in ("CAR (mean)", "CMR (median)"):
        whole = run("Re-reference", x, method=method, exclude="5")
        with in_file(x, piece_bytes=6 * 4 * 700) as y:
            pieces = run("Re-reference", y, method=method, exclude="5")
            assert isinstance(pieces.data, ComputedArray)
            np.testing.assert_array_equal(np.asarray(pieces.data), whole.data)
            np.testing.assert_array_equal(pieces.data[[4, 1], 333:4444], whole.data[[4, 1], 333:4444])
