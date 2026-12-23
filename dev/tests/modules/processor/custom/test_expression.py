"""Expression block: values, two signals, errors, safety, and its editor window."""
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
from nims.framework.datatype import SignalData
from nims.framework.graph import model as M

APP = QApplication.instance() or QApplication([])
load_plugins()

from nims.framework.gui.main_window import MainWindow  # noqa: E402  (needs the QApplication)
from nims.framework.gui.views import load_views  # noqa: E402

load_views()


def run(name, inputs, **params):
    spec = PROCESSORS[name]
    return spec.run(spec.params_cls(**params), inputs)


def expect_error(fn, *fragments):
    try:
        fn()
    except ValueError as e:
        for f in fragments:
            assert f in str(e), (f, str(e))
        return str(e)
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


# --- Expression ----------------------------------------------------------------------------------
def sig(n_ch=3, n=400, **kw):
    data = np.arange(n_ch)[:, None] * 10.0 + np.sin(np.arange(n) / 10.0)[None, :]
    return SignalData(data=data, fs=100.0, channels=list(range(1, n_ch + 1)), **kw)


def expr(formula, x, y=None):
    return run("Expression", {"x": x, "y": y}, formula=formula)["out"]


def test_expression_values():
    x = sig(channel_names=["Ref", "CA1", "CA3"], bad_channels=[3])
    d = x.data
    assert np.allclose(expr("x * 2", x).data, 2 * d) and np.allclose(expr("abs(x - 15)", x).data, np.abs(d - 15))
    assert np.allclose(expr("x - mean(x)", x).data, d - d.mean(axis=1, keepdims=True))
    assert np.allclose(expr("x - chmean(x)", x).data, d - d[:2].mean(axis=0))  # bad channel 3 left out
    assert np.allclose(expr("x - ch1", x).data, d - d[0]) and np.allclose(expr("x - {CA1}", x).data, d - d[1])
    assert np.allclose(expr("(x - mean(x)) / std(x)", x).data.std(axis=1), 1)
    assert np.allclose(expr("max(x, 5)", x).data, np.maximum(d, 5)) and np.allclose(expr("x > 5", x).data, d > 5)
    assert np.allclose(expr("rms(x)", x).data[:, 0], np.sqrt((d ** 2).mean(axis=1)))
    assert np.allclose(expr("sin(2 * pi * 5 * t) + 0 * x", x).data[0], np.sin(2 * np.pi * 5 * x.time()))
    out = expr("x ** 2", x)
    assert out.channels == x.channels and out.bad_channels == [3] and out.history[-1]["formula"] == "x ** 2"
    with collect() as w:
        assert expr("x - ch3", x).bad_channels == [1, 2, 3] and "bad channel" in w.messages[0]
    xi = SignalData(data=np.arange(6, dtype=np.int16).reshape(2, 3), fs=1.0, channels=[1, 2])
    assert expr("x / 2", xi).data.dtype == np.float32


def test_expression_two_signals_and_errors():
    x, y = sig(), sig(bad_channels=[2])
    y.data = y.data * 3
    out = expr("x - y", x, y)
    assert np.allclose(out.data, -2 * x.data) and out.bad_channels == [2]
    expect_error(lambda: expr("x - y", x), "connect a second signal to the y input")
    expect_error(lambda: expr("x - y", x, sig(n_ch=2)), "same size", "x has 3 channels", "y has 2 channels")
    expect_error(lambda: expr("x - ch9", x), "Unknown channel")
    expect_error(lambda: expr("x +", x), "Cannot read")


def test_expression_is_safe():
    x = sig()
    for bad, frag in [("__import__('os')", "Unknown function"), ("x.__class__", "Dots and square brackets"),
                      ("x[0]", "Dots and square brackets"), ("open('f')", "Unknown function"),
                      ("eval('1')", "Unknown function"), ("lambda: 1", "Only x, y"), ("[x for x in x]", "Only x, y"),
                      ("os", 'Unknown name "os"'), ("__r0", "Unknown name"), ("'text'", "only numbers"),
                      ("mean(x, axis=0)", "separated by commas"), ("x if x else 1", "Only x, y")]:
        expect_error(lambda b=bad: expr(b, x), "Expression", frag)


# --- editor windows (offscreen) ------------------------------------------------------------------
TABLE_CODE = ("return {'cond': ['ctrl'] * 6 + ['drug'] * 6, 'animal': list(range(6)) * 2,\n"
              "        'power': [1, 2, 1, 2, 1, 2, 7, 8, 6, 9, 7, 8]}\n")


def _window(tmp):
    p = os.path.join(tmp, "raw.npz")
    sig(n_ch=3, n=1000).save(p)
    w = MainWindow()
    w.resize(1200, 800)
    w.show()
    w.add_data_files([p], QPointF(0, 0))
    data = next(n for n in w.graph.nodes.values() if isinstance(n, M.DataNode))
    return w, data


def _close(w, *windows):
    for x in windows:
        x.close()
    w.dirty = False
    w.live.wait(5000)
    w.close()
    pump(timeout=0.05)


def test_expression_window():
    with tempfile.TemporaryDirectory() as tmp:
        w, data = _window(tmp)
        node = w.add_processor("Expression", QPointF(300, 0))
        w.graph.connect(data, "out", node, "x")
        w.on_double_click(node)
        win = w._viewer_windows[node.id]
        try:
            assert pump(lambda: win.chan_combo.count() == 3 and win.last_outputs is not None)
            win.set_formula("x * ")  # invalid: shown, not written
            assert node.params.formula == "x" and "Cannot read" in win.message.text()
            win.edit.setText("x")
            win.edit.selectAll()
            win.insert_function("abs")
            assert win.edit.text() == "abs(x)"
            win.chan_combo.setCurrentIndex(1)
            win.insert(" - ")
            win.insert_channel()
            win.commit()
            assert node.params.formula == "abs(x) - ch2"
            assert pump(lambda: "✓ out = abs(x) - ch2" in win.message.text())
            win.set_formula("x - y")  # y is not connected: the block's error appears in the window
            assert node.params.formula == "x - y"
            assert pump(lambda: "connect a second signal" in win.message.text())
            win.examples.activated.emit(4)  # "x - chmean(x)" (0 = "Examples…")
            assert node.params.formula == "x - chmean(x)"
            panel = w.scene.node_items[node.id].param_panel
            pump(timeout=0.2)
            assert "x - chmean(x)" in panel.summary.text()
        finally:
            _close(w, win)


def test_y_starting_later_moves_its_bad_intervals_to_x_time():
    """x - y with y starting 5 s later: y is used sample by sample, so y's artifact at 6–7 s (its 1–2 s) is at x's
    1–2 s in the result, with a warning."""
    from nims.framework.core.warnings import collect
    x = SignalData(data=np.zeros((1, 10000), np.float32), fs=1000.0, channels=[1])
    y = SignalData(data=np.ones((1, 10000), np.float32), fs=1000.0, channels=[1], t0=5.0, bad_intervals=[[6.0, 7.0]])
    with collect() as warned:
        out = run("Expression", {"x": x, "y": y}, formula="x - y")["out"]
    assert out.bad_intervals == [[1.0, 2.0]]
    assert any("start at different times" in m for m in warned.messages), warned.messages
