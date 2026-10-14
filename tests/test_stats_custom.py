"""Statistics blocks (numbers checked against scipy / numpy), table tools, the group plot scope, the
Expression block (values + safety) and the Python block (results + error lines), plus their editor
windows (offscreen GUI)."""
import json
import os
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import numpy as np
import pandas as pd
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QApplication
from scipy import stats

from nims.core import load_plugins
from nims.core.registry import PROCESSORS
from nims.core.warnings import collect
from nims.data import SignalData, TableData
from nims.graph import model as M

APP = QApplication.instance() or QApplication([])
load_plugins()

from nims.gui.main_window import MainWindow  # noqa: E402  (needs the QApplication)
from nims.gui.main_window.block_actions import block_kind  # noqa: E402
from nims.gui.scopes import SCOPES, load_scopes  # noqa: E402

load_scopes()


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


def group(t: TableData, g: str, col="power") -> np.ndarray:
    return t.df.loc[t.df["cond"] == g, col].to_numpy(float)


# --- statistics ---------------------------------------------------------------------------
def test_descriptive_summary_matches_numpy():
    t = table()
    out = run("Descriptive summary", {"in": t}, values=json.dumps(["power"]), group_by=json.dumps(["cond"]))["out"].df
    assert list(out.columns) == ["cond", "variable", "n", "mean", "SD", "SEM", "median", "min", "max"]
    assert list(out["cond"]) == ["ctrl", "drug", "high"]
    for _, row in out.iterrows():
        v = group(t, row["cond"])
        assert row["n"] == len(v) and np.isclose(row["mean"], v.mean()) and np.isclose(row["SD"], v.std(ddof=1))
        assert np.isclose(row["SEM"], v.std(ddof=1) / np.sqrt(len(v))) and np.isclose(row["median"], np.median(v))
        assert np.isclose(row["min"], v.min()) and np.isclose(row["max"], v.max())
    whole = run("Descriptive summary", {"in": t})["out"].df  # no choice: every number column, no groups
    assert list(whole["variable"]) == ["power", "rate"] and whole["n"].tolist() == [36, 36]
    expect_error(lambda: run("Descriptive summary", {"in": t}, group_by='["nope"]'), "'nope'", "not in the table")


def test_compare_two_groups_matches_scipy():
    t = table()
    a, b = group(t, "ctrl"), group(t, "drug")
    common = dict(values='["power"]', group="cond", group_a="ctrl", group_b="drug")
    for test, ref in [("Welch t-test", stats.ttest_ind(b, a, equal_var=False)),
                      ("Student t-test", stats.ttest_ind(b, a)),
                      ("Mann-Whitney U", stats.mannwhitneyu(a, b, alternative="two-sided"))]:
        row = run("Compare two groups", {"in": t}, test=test, **common)["out"].df.iloc[0]
        assert np.isclose(row["p"], ref.pvalue) and np.isclose(row["statistic"], ref.statistic), test
        assert row["significant"] == ("yes" if ref.pvalue < 0.05 else "no")
        assert row["group A"] == "ctrl" and row["n A"] == 12 and np.isclose(row["difference (B - A)"], b.mean() - a.mean())
    sp = np.sqrt((11 * a.var(ddof=1) + 11 * b.var(ddof=1)) / 22)
    assert np.isclose(row["Cohen's d"], (b.mean() - a.mean()) / sp)
    # paired by animal, with the rows of B in another order: pairs must follow the animal column
    df = t.df.copy()
    shuffled = pd.concat([df[df.cond == "ctrl"], df[df.cond == "drug"].iloc[::-1]], ignore_index=True)
    tp = TableData(df=shuffled)
    for test, fn in [("Paired t-test", stats.ttest_rel), ("Wilcoxon signed-rank", stats.wilcoxon)]:
        row = run("Compare two groups", {"in": tp}, test=test, pair_by="animal", **common)["out"].df.iloc[0]
        ref = fn(b, a)
        assert np.isclose(row["p"], ref.pvalue), test
    d = b - a
    assert np.isclose(row["Cohen's d"], d.mean() / d.std(ddof=1))
    # plain-language conclusion
    strong = TableData.from_columns({"g": ["x"] * 5 + ["y"] * 5, "v": [1, 2, 1, 2, 1, 9, 8, 9, 8, 9]})
    row = run("Compare two groups", {"in": strong}, values='["v"]', group="g")["out"].df.iloc[0]
    assert row["conclusion"].startswith("p < 0.001 → significant: v is higher in y")
    assert "large effect" in row["conclusion"]


def test_compare_two_groups_choices_and_errors():
    t = table()
    with collect() as w:  # 3 groups, none chosen: the first two, with a warning
        row = run("Compare two groups", {"in": t}, values='["power"]', group="cond")["out"].df.iloc[0]
    assert (row["group A"], row["group B"]) == ("ctrl", "drug") and "3 groups" in w.messages[0]
    expect_error(lambda: run("Compare two groups", {"in": t}, values='["power"]'), "choose the group column")
    expect_error(lambda: run("Compare two groups", {"in": t}, group="cond"), "value column")
    expect_error(lambda: run("Compare two groups", {"in": t}, values='["power"]', group="cond", group_a="nope"),
                 "group 'nope' is not in column 'cond'")
    uneven = TableData(df=t.df.iloc[:20])
    expect_error(lambda: run("Compare two groups", {"in": uneven}, values='["power"]', group="cond",
                             test="Paired t-test"), "same number of rows", "Pair rows by")
    expect_error(lambda: run("Compare two groups", {"in": None}), "must be a table")


def test_compare_groups_matches_scipy():
    t = table()
    xs = [group(t, g) for g in ("ctrl", "drug", "high")]
    out = run("Compare 3+ groups", {"in": t}, values='["power"]', group="cond")
    row = out["out"].df.iloc[0]
    ref = stats.f_oneway(*xs)
    assert np.isclose(row["p"], ref.pvalue) and np.isclose(row["statistic"], ref.statistic) and row["df"] == "2, 33"
    allx = np.concatenate(xs)
    eta = sum(len(x) * (x.mean() - allx.mean()) ** 2 for x in xs) / ((allx - allx.mean()) ** 2).sum()
    assert np.isclose(row["effect size"], eta) and row["significant"] == "yes"
    post = out["posthoc"].df
    tk = stats.tukey_hsd(*xs)
    assert [(r["group A"], r["group B"]) for _, r in post.iterrows()] == [("ctrl", "drug"), ("ctrl", "high"), ("drug", "high")]
    assert np.allclose(post["p (adjusted)"], [tk.pvalue[0, 1], tk.pvalue[0, 2], tk.pvalue[1, 2]])
    # Kruskal-Wallis + Bonferroni Mann-Whitney (Tukey falls back, with a warning)
    with collect() as w:
        out = run("Compare 3+ groups", {"in": t}, values='["power"]', group="cond", test="Kruskal-Wallis")
    assert any("Bonferroni" in m for m in w.messages)
    assert np.isclose(out["out"].df.iloc[0]["p"], stats.kruskal(*xs).pvalue)
    mw = stats.mannwhitneyu(xs[0], xs[2], alternative="two-sided").pvalue
    assert np.isclose(out["posthoc"].df.iloc[1]["p (adjusted)"], min(1.0, 3 * mw))
    # chosen groups only, no post-hoc
    with collect() as w:
        out = run("Compare 3+ groups", {"in": t}, values='["power"]', group="cond", groups='["ctrl", "high"]',
                  posthoc="None")
    assert "only 2 groups" in w.messages[0]
    assert np.isclose(out["out"].df.iloc[0]["p"], stats.f_oneway(xs[0], xs[2]).pvalue) and out["posthoc"].n_rows == 0
    expect_error(lambda: run("Compare 3+ groups", {"in": t}, values='["power"]', group="cond", groups='["ctrl"]'),
                 "at least 2 groups")


def test_correlation_matches_scipy():
    t = table()
    out = run("Correlation", {"in": t}, x="power", y="rate")["out"].df.iloc[0]
    ref = stats.pearsonr(t.df["power"], t.df["rate"])
    assert out["n"] == 36 and np.isclose(out["r"], ref.statistic) and np.isclose(out["p"], ref.pvalue)
    by = run("Correlation", {"in": t}, x="power", y="rate", method="Spearman", group_by='["cond"]')["out"].df
    assert list(by["cond"]) == ["ctrl", "drug", "high"]
    ref = stats.spearmanr(group(t, "drug"), group(t, "drug", "rate"))
    assert np.isclose(by.iloc[1]["r"], ref.statistic) and np.isclose(by.iloc[1]["p"], ref.pvalue)
    line = TableData.from_columns({"a": [1, 2, 3, 4, 5], "b": [2.1, 3.9, 6.2, 8.1, 9.8]})
    row = run("Correlation", {"in": line}, x="a", y="b")["out"].df.iloc[0]
    assert row["strength"] == "strong" and row["direction"] == "positive"
    assert "when a goes up, b tends to go up" in row["conclusion"]
    expect_error(lambda: run("Correlation", {"in": t}, x="power"), "Y column")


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


def test_statistics_have_their_own_palette_and_editor_form():
    stats_blocks = ["Descriptive summary", "Compare two groups", "Compare 3+ groups", "Correlation", "Filter rows",
                    "Select columns"]
    for name in stats_blocks:
        spec = PROCESSORS[name]
        assert block_kind(spec) == "statistics" and spec.window == "Statistics form"
        from nims.core.params import describe as fields
        assert all(f.hidden for f in fields(spec.params_cls))  # everything is chosen in the form window
    assert block_kind(PROCESSORS["Expression"]) == "processor" and PROCESSORS["Python"].category == "Custom"


# --- group plot scope ------------------------------------------------------------------------
def test_group_plot_scope():
    from nims.gui.scopes.group_plot import box_stats
    spec = next(s for s in SCOPES if s.name.startswith("Group plot"))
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
            from nims.gui.figures import save_figure
            from nims.gui.figures.extract import extract
            path = save_figure(scope, os.path.join(tmp, "plot.png"))   # the graph only
            assert os.path.getsize(path) > 1000
            assert not extract(scope.plot.plotItem).skipped   # the Pro editor can redraw it
    finally:
        scope.close()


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


def test_statistics_toolbar_menu():
    with tempfile.TemporaryDirectory() as tmp:
        w, _ = _window(tmp)
        try:
            menu = w.block_menus["statistics"]
            names = [a.text() for a in menu.actions()]
            assert "Compare two groups" in names and "Filter rows" in names  # one category: no sub-menu
            proc = [a.text() for m in w.block_menus["processor"].actions() if m.menu() for a in m.menu().actions()]
            assert "Compare two groups" not in proc and "Expression" in proc and "Python" in proc
        finally:
            _close(w)


def test_compare_two_form_window():
    with tempfile.TemporaryDirectory() as tmp:
        w, _ = _window(tmp)
        src = w.add_processor("Python", QPointF(0, 200))
        src.set_params(PROCESSORS["Python"].params_cls(code=TABLE_CODE))
        node = w.add_processor("Compare two groups", QPointF(300, 200))
        w.graph.connect(src, "out", node, "in")
        assert w._has_editor_window(node)
        w.on_double_click(node)
        win = w._viewer_windows[node.id]
        try:
            assert pump(lambda: win.df is not None)
            group = win.controls["group"]
            assert group.itemText(0) == "(choose…)" and [group.itemText(i) for i in range(1, group.count())] == \
                ["cond", "animal", "power"]
            values = win.controls["values"]
            assert [values.item(i).text() for i in range(values.count())] == ["animal", "power"]  # numbers only
            assert pump(lambda: "choose the group column" in win.conclusion_text())  # the block's error, in words
            group.setCurrentIndex(group.findData("cond"))
            assert node.params.group == "cond"
            a = win.controls["group_a"]
            assert [a.itemText(i) for i in range(a.count())] == ["(automatic)", "ctrl", "drug"]
            values.item(1).setCheckState(Qt.Checked)
            assert node.params.values == '["power"]'
            assert pump(lambda: "significant: power is higher in drug" in win.conclusion_text())
            assert win.scopes["out"].table.rowCount() == 1
            assert not win.controls["pair_by"].isVisible()  # only for paired tests
            test = win.controls["test"]
            test.setCurrentIndex(test.findData("Paired t-test"))
            assert node.params.test == "Paired t-test" and win.controls["pair_by"].isVisible()
            pb = win.controls["pair_by"]
            pb.setCurrentIndex(pb.findData("animal"))
            assert node.params.pair_by == "animal"
            assert pump(lambda: win.scopes["out"].data.df.iloc[0]["test"] == "Paired t-test")
            win.set_field("group", "animal")  # a new group column clears the chosen groups
            assert node.params.group == "animal"
            panel = w.scene.node_items[node.id].param_panel
            assert panel is not None and panel.edit_button is not None and not panel.editors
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
