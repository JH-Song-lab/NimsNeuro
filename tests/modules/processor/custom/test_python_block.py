"""Python block: results of each kind, errors with line numbers, and its code window."""
import os
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import numpy as np
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QApplication
from scipy import stats

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.warnings import collect
from nims.framework.datatype import SignalData, TableData
from nims.framework.graph import model as M

APP = QApplication.instance() or QApplication([])
load_plugins()

from nims.framework.gui.main_window import MainWindow  # noqa: E402  (needs the QApplication)
from nims.framework.gui.views import load_views  # noqa: E402

load_views()


def table(seed=0) -> TableData:
    rng = np.random.default_rng(seed)
    n = 12
    return TableData.from_columns({
        "cond": ["ctrl"] * n + ["drug"] * n + ["high"] * n,
        "animal": [f"a{i}" for i in range(n)] * 3,
        "power": np.r_[rng.normal(1, 1, n), rng.normal(1.8, 1, n), rng.normal(3, 1, n)],
        "rate": rng.normal(0, 1, 3 * n),
    })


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


# --- Python block ------------------------------------------------------------------------------
def py(code, *inputs, **params):
    return run("Python", {"in": list(inputs)}, code=code, **params)["out"]


def test_python_block_results():
    x = sig(bad_channels=[2])
    out = py("return x.data * 2", x)
    assert isinstance(out, SignalData) and np.allclose(out.data, 2 * x.data) and out.bad_channels == [2]
    t = py("rms = np.sqrt(np.mean(x.data ** 2, axis=1))\nreturn {'channel': x.channels, 'rms': rms}", x)
    assert isinstance(t, TableData) and t.columns == ["channel", "rms"] and t.n_rows == 3
    assert py("return [{'a': 1}, {'a': 2}]").n_rows == 2 and py("return {'mean': 3.5}").df.iloc[0]["mean"] == 3.5
    assert py("return 7", x).df.iloc[0]["value"] == 7.0
    two = py("return np.mean([s.data for s in inputs], axis=0)", x, sig())
    assert np.allclose(two.data, x.data)
    with collect() as w:
        one = py("return x.data[:1] + 1", x)
    assert one.channels == [1] and "numbered" in w.messages[0]
    assert py("return stats.norm.cdf(0)").df.iloc[0]["value"] == 0.5
    assert py("df = x.df\nreturn df[df['power'] > 2]", table()).n_rows == int((table().df["power"] > 2).sum())
    spec = PROCESSORS["Python"]
    assert spec.outputs_for(spec.params_cls(returns="Table")) == {"out": TableData}
    with collect() as w:
        py("return x", x, returns="Table")
    assert "output port says Table" in w.messages[0]


def test_python_block_errors_have_line_numbers():
    x = sig()
    e = expect_error(lambda: py("a = 1\n\nb = missing + a\nreturn b", x), "Python block, line 3", "NameError",
                     "3 | b = missing + a")
    assert "missing" in e
    expect_error(lambda: py("a = (1,\nreturn a", x), "Python block, line 1", "syntax error")
    expect_error(lambda: py("y = 1", x), "returned nothing", "return")
    expect_error(lambda: py("return 'text'", x), "cannot use a returned str")
    expect_error(lambda: py("return np.zeros(3)"), "first input is missing")
    expect_error(lambda: py("def f():\n    return 1 / 0\nreturn f()", x), "line 2", "ZeroDivisionError")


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


def test_python_window():
    with tempfile.TemporaryDirectory() as tmp:
        w, data = _window(tmp)
        node = w.add_processor("Python", QPointF(300, 0))
        w.graph.connect(data, "out", node, "in1")
        w.on_double_click(node)
        win = w._viewer_windows[node.id]
        try:
            assert pump(lambda: "x = inputs[0]" in win.inputs_label.text() and "Continuous" in win.result.text())
            assert pump(lambda: node.params.returns == SignalData.label) and node.outputs()["out"] is SignalData
            win.editor.setPlainText("a = 1\nb = nope\nreturn x")
            assert win.dirty and "not run yet" in win.dirty_label.text() and node.params.code.startswith("#")
            win.run()
            assert node.params.code == "a = 1\nb = nope\nreturn x" and not win.dirty
            assert pump(lambda: "line 2" in win.result.text())
            assert "NameError" in win.result.text() and len(win.editor.extraSelections()) == 1
            win.set_code("return {'channel': x.channels, 'mean': x.data.mean(axis=1)}")
            assert pump(lambda: "Table" in win.result.text())
            assert pump(lambda: node.params.returns == "Table") and node.outputs()["out"] is TableData
            assert not win.editor.extraSelections()
            win.editor.setPlainText("return x")  # closing the window keeps the typed code
            win.close()
            assert node.params.code == "return x"
        finally:
            _close(w)


def test_an_array_with_other_channels_drops_the_input_channels_positions_and_units():
    spec = PROCESSORS["Python"]
    x = SignalData(data=np.ones((3, 100), np.float32), fs=1000.0, channels=[1, 2, 3],
                   electrodes={"1": {"x": 0.0, "y": 0.0}, "2": {"x": 10.0, "y": 20.0}}, channel_units={"1": "g"})
    with collect():
        out = spec.run(spec.params_cls(code="return x.data[1:2] - x.data[2:3]\n"), {"in": [x]})["out"]
    assert out.channels == [1] and out.electrodes == {} and out.channel_units == {} and out.unit_of(1) == "a.u."
