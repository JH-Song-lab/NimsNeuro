"""Statistics blocks (numbers checked against scipy / numpy), table tools, the group plot, and their form
windows (offscreen)."""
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
    summary = run("Descriptive summary", {"in": t}, values=json.dumps(["power"]), group_by=json.dumps(["cond"]))["out"]
    assert summary.ids == ["cond", "variable"] and summary.role("mean") == "value"
    two = run("Compare two groups", {"in": table()}, values=json.dumps(["power", "rate"]), group="cond",
              group_a="ctrl", group_b="drug")["out"]
    assert two.ids == ["variable"] and two.role("p") == "value" and two.role("conclusion") == "info"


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


def test_paired_rows_without_a_pairing_id_have_no_partner():
    df = pd.DataFrame({"animal": ["M1", "M2", "M3", np.nan, "M1", "M2", "M3", np.nan],
                       "group": ["A", "A", "A", "A", "B", "B", "B", "B"],
                       "val": [1.0, 2.0, 3.0, 100.0, 2.0, 3.0, 4.0, 500.0]})
    spec = PROCESSORS["Compare two groups"]
    with collect() as w:
        row = spec.run(spec.params_cls(values='["val"]', group="group", group_a="A", group_b="B",
                                       test="Paired t-test", pair_by="animal"),
                       {"in": TableData.from_columns(df)})["out"].df.iloc[0]
    assert row["n A"] == 3 and row["difference (B - A)"] == 1.0 and any("no 'animal' value" in m for m in w.messages)


def test_a_group_column_named_like_a_result_column_is_refused_with_a_reason():
    t = TableData.from_columns(pd.DataFrame({"variable": ["a", "a", "b", "b", "a", "b"], "x": [1, 2, 3, 4, 5, 6],
                                             "y": [2, 4, 6, 8, 10, 13]}))
    for name, kw in (("Descriptive summary", dict(values='["x"]', group_by='["variable"]')),
                     ("Correlation", dict(x="x", y="y", group_by='["x"]'))):
        spec = PROCESSORS[name]
        try:
            spec.run(spec.params_cls(**kw), {"in": t})
            raise AssertionError(name)
        except ValueError as e:
            assert "has the name of a result column" in str(e), name
