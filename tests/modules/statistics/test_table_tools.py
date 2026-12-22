"""Table tools (Filter rows, Select columns) with their form windows (offscreen), and the group plot. The tests of the
statistics themselves: test_two_groups, test_many_groups, test_relation, test_correct_p."""
import json
import os
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QApplication

from nims.framework.core import load_plugins
from nims.framework.core import code_approval
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.warnings import collect
from nims.framework.datatype import SignalData, TableData
from nims.framework.graph import model as M

APP = QApplication.instance() or QApplication([])
load_plugins()

from nims.framework.gui.main_window import MainWindow  # noqa: E402  (needs the QApplication)
from nims.framework.gui.views import VIEWS, load_views  # noqa: E402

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


# --- table tools ---------------------------------------------------------------------------
def test_filter_rows_and_select_columns():
    t = table()
    gt = run("Filter rows", {"in": t}, column="power", op=">", value="2")["out"]
    assert gt.n_rows == int((t.df["power"] > 2).sum()) and (gt.df["power"] > 2).all()
    drug = run("Filter rows", {"in": t}, column="cond", op="=", value="drug")["out"]
    assert drug.n_rows == 12 and set(drug.df["cond"]) == {"drug"}
    rest = run("Filter rows", {"in": t}, column="cond", op="=", value="drug", mode="Remove matching rows")["out"]
    assert rest.n_rows == 24 and "drug" not in set(rest.df["cond"])
    assert run("Filter rows", {"in": t}, column="animal", op="contains", value="A1")["out"].n_rows == 9  # a1, a10, a11
    holes = TableData.from_columns({"v": [1.0, None, 3.0]})
    assert run("Filter rows", {"in": holes}, column="v", op="is empty")["out"].n_rows == 1
    expect_error(lambda: run("Filter rows", {"in": t}, column="power", op=">", value="abc"), "needs a number")
    with collect() as w:
        assert run("Filter rows", {"in": t})["out"].n_rows == 36 and "no condition" in w.messages[0]
    sel = run("Select columns", {"in": t}, columns=json.dumps([["power", "Power (uV²)"], ["cond", ""]]))["out"]
    assert sel.columns == ["Power (uV²)", "cond"] and np.allclose(sel.df["Power (uV²)"], t.df["power"])
    assert sel.history[-1]["op"] == "Select columns"
    expect_error(lambda: run("Select columns", {"in": t}, columns=json.dumps([["power", "x"], ["rate", "x"]])),
                 "two columns would be called x")
    assert PROCESSORS["Select columns"].describe(PROCESSORS["Select columns"].params_cls(
        columns=json.dumps([["power", "P"]]))) == [("columns", "power → P")]


def test_filter_rows_comparisons_at_the_limit():
    t = TableData.from_columns({"v": [1.0, 2.0, 3.0]})
    for op, kept in ((">", [3]), ("≥", [2, 3]), ("<", [1]), ("≤", [1, 2]), ("=", [2]), ("≠", [1, 3])):
        assert list(run("Filter rows", {"in": t}, column="v", op=op, value="2")["out"].df["v"]) == kept, op


def test_table_tools_carry_the_column_roles():
    t = TableData.from_columns({"animal": ["a1", "a1", "a2", "a2"], "cond": ["ctrl", "drug"] * 2,
                                "power": [1.0, 2.0, 3.0, 4.0]}, ids=["animal", "cond"])
    assert run("Filter rows", {"in": t}, column="cond", op="=", value="drug")["out"].roles == t.roles
    sel = run("Select columns", {"in": t}, columns=json.dumps([["animal", ""], ["cond", ""], ["power", "P"]]))["out"]
    assert sel.roles == {"animal": "id", "cond": "id", "P": "value"}
    # without one id column the rest no longer tells the rows apart: it becomes information
    with collect() as w:
        part = run("Select columns", {"in": t}, columns=json.dumps([["animal", ""], ["power", ""]]))["out"]
    assert part.ids == [] and part.role("animal") == "info" and "no longer one per" in w.messages[0]


# --- group plot scope ------------------------------------------------------------------------
def test_group_plot_scope():
    from nims.modules.viewer.bar_box_plot_view_window import box_stats
    spec = VIEWS["Bar / box plot view"]
    t = table()
    scope = spec.factory(t, "t", None)
    try:
        assert scope.value_combo.currentText() == "power" and scope.group_combo.currentText() == "cond"
        names = [g for g, _ in scope.groups()]
        assert names == ["ctrl", "drug", "high"] and "n = 12" in scope.info.text()
        scope.set_columns("rate", "cond", "Box plot")
        b = box_stats(np.array([1, 2, 3, 4, 100.0]))
        assert b["median"] == 3 and b["high"] == 4 and list(b["outliers"]) == [100]
        scope.update_data(table(1))  # live update keeps the choice
        assert scope.value_combo.currentText() == "rate" and scope.kind_combo.currentText() == "Box plot"
        with tempfile.TemporaryDirectory() as tmp:
            from nims.framework.gui.figures import save_figure
            from nims.framework.gui.figures.extract import extract
            path = save_figure(scope, os.path.join(tmp, "plot.png"))   # the graph only
            assert os.path.getsize(path) > 1000
            assert not extract(scope.plot.plotItem).skipped   # the Pro editor can redraw it
    finally:
        scope.close()


# --- Expression ----------------------------------------------------------------------------------
def sig(n_ch=3, n=400, **kw):
    data = np.arange(n_ch)[:, None] * 10.0 + np.sin(np.arange(n) / 10.0)[None, :]
    return SignalData(data=data, fs=100.0, channels=list(range(1, n_ch + 1)), **kw)


# --- editor windows (offscreen) ------------------------------------------------------------------
TABLE_CODE = ("return {'cond': ['ctrl'] * 6 + ['drug'] * 6, 'animal': list(range(6)) * 2,\n"
              "        'power': [1, 2, 1, 2, 1, 2, 7, 8, 6, 9, 7, 8]}\n")
code_approval.approve(TABLE_CODE)   # the test's own code (a block's code runs only when approved on this PC)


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


def test_filter_rows_form_window():
    with tempfile.TemporaryDirectory() as tmp:
        w, _ = _window(tmp)
        src = w.add_processor("Python", QPointF(0, 200))
        src.set_params(PROCESSORS["Python"].params_cls(code=TABLE_CODE))
        node = w.add_processor("Filter rows", QPointF(300, 200))
        w.graph.connect(src, "out", node, "in")
        assert w._has_editor_window(node)
        w.on_double_click(node)
        win = w._viewer_windows[node.id]
        try:
            assert pump(lambda: win.df is not None)
            column, value = win.controls["column"], win.controls["value"]
            assert [column.itemText(i) for i in range(column.count())] == ["(choose…)", "cond", "animal", "power"]
            column.setCurrentIndex(column.findData("cond"))
            assert node.params.column == "cond" and [value.itemText(i) for i in range(value.count())] == ["ctrl", "drug"]
            value.setCurrentIndex(1)
            assert node.params.value == "drug"
            assert pump(lambda: win.scopes.get("out") is not None and win.scopes["out"].table.rowCount() == 6)
            win.set_field("op", ">")
            assert pump(lambda: "needs a number" in win.conclusion_text())      # the block's error, in words
            column.setCurrentIndex(column.findData("power"))                    # another column: its value is cleared
            assert node.params.value == ""
            win.set_field("op", "is empty")
            assert not win.controls["value"].isVisible()                        # only for conditions with a value
        finally:
            _close(w, win)


def test_select_columns_form_window():
    with tempfile.TemporaryDirectory() as tmp:
        w, _ = _window(tmp)
        src = w.add_processor("Python", QPointF(0, 200))
        src.set_params(PROCESSORS["Python"].params_cls(code=TABLE_CODE))
        node = w.add_processor("Select columns", QPointF(300, 200))
        w.graph.connect(src, "out", node, "in")
        w.on_double_click(node)
        win = w._viewer_windows[node.id]
        try:
            rt = win.controls["columns"]
            assert pump(lambda: rt.table.rowCount() == 3)
            assert [r[0] for r in rt.rows()] == ["cond", "animal", "power"] and all(r[2] for r in rt.rows())
            rt.table.item(1, 0).setCheckState(Qt.Unchecked)  # drop "animal"
            assert json.loads(node.params.columns) == [["cond", ""], ["power", ""]]
            rt.table.setCurrentCell(2, 0)
            rt.move(-1)  # power before animal …
            rt.table.setCurrentCell(1, 0)
            rt.move(-1)  # … and before cond
            rt.table.item(0, 1).setText("Power")
            assert json.loads(node.params.columns) == [["power", "Power"], ["cond", ""]]
            assert pump(lambda: win.scopes.get("out") is not None and win.scopes["out"].data.columns == ["Power", "cond"])
        finally:
            _close(w, win)
