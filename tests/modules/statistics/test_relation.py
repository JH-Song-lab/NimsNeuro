"""Statistics ▸ Relation (Pearson and Spearman correlation) and Describe: numbers worked out by hand, counted or compared
with scipy; what one point is; values of two blocks; refusals; the editor windows (offscreen)."""
from itertools import permutations

import numpy as np
from PySide6.QtCore import QPointF
from scipy import stats

from helpers.qt import close_window, main_window, pump
from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.warnings import collect
from nims.framework.datatype import TableData
from nims.modlib.internal.statistics.common import dump_list

load_plugins()

X, Y = [1.0, 2.0, 3.0, 4.0, 7.0], [2.0, 1.0, 4.0, 3.0, 9.0]


def rec(theta: float, gamma: float, width: float = 0.0) -> TableData:
    """A recording: power per channel × band (channels ±0.5 around the given value) and a second value."""
    return TableData.from_records([{"channel": c, "band": b, "power": v + d, "width": width + d}
                                   for b, v in (("Theta", theta), ("Gamma", gamma)) for c, d in ((1, -0.5), (2, 0.5))],
                                  ids=["channel", "band"])


def rate(v: float) -> TableData:
    return TableData.from_records([{"unit": u, "rate": v + d} for u, d in ((1, -1.0), (2, 0.0), (3, 1.0))], ids=["unit"])


def one(v, w) -> TableData:
    return TableData.from_records([{"unit": u, "a": x, "b": y} for u, (x, y) in enumerate(zip(v, w), 1)], ids=["unit"])


def run(block, inputs, **settings):
    spec = PROCESSORS[block]
    settings = {k: dump_list(v) if isinstance(v, list) else v for k, v in settings.items()}
    with collect() as w:
        out = spec.run(spec.params_cls(**settings), inputs)
    return out["out"].df, out["samples"].df, w.messages, out


def test_pearson_has_the_values_worked_out_by_hand():
    # means 3.4 and 3.8; Sxy = 26.4, Sxx = 21.2, Syy = 38.8: r = 26.4 / √(21.2 · 38.8), slope 26.4 / 21.2
    df, points, _, out = run("Pearson correlation", {"x": [one(X, Y)]}, x_values=["a"], y_values=["b"], sample="unit")
    row, r = df.iloc[0], 26.4 / np.sqrt(21.2 * 38.8)
    assert np.isclose(row["r"], r) and np.isclose(row["slope"], 26.4 / 21.2) and row["n"] == 5
    assert np.isclose(row["intercept"], 3.8 - 3.4 * 26.4 / 21.2)
    assert np.isclose(row["p"], 2 * stats.t.sf(r * np.sqrt(3 / (1 - r * r)), 3))
    assert np.allclose(row[["95% CI low", "95% CI high"]].astype(float), np.tanh(np.arctanh(r) + np.array([-1, 1]) * 1.959964 / np.sqrt(2)))
    assert "b tends to be higher" in row["conclusion"] and len(points) == 5
    assert out["out"].ids == ["x", "y"] and out["out"].history[-1]["op"] == "Pearson correlation"
    df, _, _, _ = run("Pearson correlation", {"x": [one(X, [-v for v in Y])]}, x_values=["a"], y_values=["b"], sample="unit")
    assert np.isclose(df["r"][0], -r) and "b tends to be lower" in df["conclusion"][0]


def test_spearman_counts_every_order_of_the_ranks():
    for y in (Y, [1.0, 1.0, 2.0, 5.0, 5.0]):                       # without and with ties
        df, _, _, _ = run("Spearman correlation", {"x": [one(X, y)]}, x_values=["a"], y_values=["b"], sample="unit")
        rx, ry = stats.rankdata(X), stats.rankdata(y)
        rho = np.corrcoef(rx, ry)[0, 1]
        every = [abs(np.corrcoef(rx, o)[0, 1]) for o in permutations(ry)]
        assert np.isclose(df["rho"][0], rho) and np.isclose(df["p"][0], np.mean(np.array(every) >= abs(rho) - 1e-9))
        assert df["p method"][0] == "exact"
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=12), rng.normal(size=12)
    df, _, _, _ = run("Spearman correlation", {"x": [one(a, b)]}, x_values=["a"], y_values=["b"], sample="unit")
    assert df["p method"][0] == "t approximation" and np.isclose(df["p"][0], stats.spearmanr(a, b).pvalue)
    # a curved but always rising relation is perfect for ranks; 4 points: at best 2 of 24 orders = 0.083
    df, _, msgs, _ = run("Spearman correlation", {"x": [one([1, 2, 3, 4], [1, 8, 27, 64])]}, x_values=["a"], y_values=["b"],
                         sample="unit")
    assert np.isclose(df["rho"][0], 1) and np.isclose(df["p"][0], 2 / 24) and any("too few samples" in m for m in msgs)
    _, _, msgs, _ = run("Spearman correlation", {"x": [one([1, 2, 3, 4], [2, 1, 3, 4])]}, x_values=["a"], y_values=["b"],
                        sample="unit")
    assert any("0.083" in m for m in msgs), msgs


def test_values_of_two_blocks_belong_together_by_order_and_each_band_is_tested():
    gamma = [5.0, 1.0, 4.0, 2.0, 3.0]
    ins = {"x": [rec(t, g) for t, g in zip(X, gamma)], "y": [rate(v) for v in Y]}
    df, points, _, out = run("Pearson correlation", ins, x_values=["power"], y_values=["rate"], split=["band"])
    got = df.set_index("band")                                     # the band is in the x tables only
    p = [stats.pearsonr(v, Y).pvalue for v in (X, gamma)]
    for band, v, raw in zip(("Theta", "Gamma"), (X, gamma), p):
        assert np.isclose(got.loc[band, "r"], stats.pearsonr(v, Y).statistic) and np.isclose(got.loc[band, "p"], raw)
    assert np.isclose(got["p (corrected)"].min(), min(1, 2 * min(p)))      # Holm over the two bands
    assert len(points) == 10 and out["out"].ids == ["band", "x", "y"]


def test_the_same_value_from_two_blocks_keeps_both():
    ins = {"x": [rec(v, 0) for v in X], "y": [rec(v, 0) for v in Y]}
    df, points, _, _ = run("Pearson correlation", ins, x_values=["power"], y_values=["power"], split=["band"], correction="None")
    row = df.set_index("band").loc["Theta"]
    assert (row["x"], row["y"]) == ("power (x)", "power (y)") and np.isclose(row["r"], stats.pearsonr(X, Y).statistic)
    assert "does not vary" in df.set_index("band").loc["Gamma", "conclusion"]


def test_what_one_point_is():
    tables = [rec(v, 2 * v, w) for v, w in zip(X, Y)]
    kw = dict(x_values=["power"], y_values=["width"])
    assert run("Pearson correlation", {"x": tables}, split=["band"], **kw)[0]["n"].tolist() == [5, 5]     # each input
    assert run("Pearson correlation", {"x": tables}, split=["band"], sample="channel", **kw)[0]["n"].tolist() == [10, 10]
    df, _, _, _ = run("Pearson correlation", {"x": tables[:1]}, sample="each row", **kw)
    assert df["n"][0] == 4 and "one sample = one row" in df["conclusion"][0].lower()


def test_only_what_is_averaged_is_said():
    """A For each sweep: "run" only numbers the parameter values, so it is not averaged once those are chosen."""
    from nims.modlib.internal.windows.sample_form import averaging_note
    runs = [{"Seed": s, "SD": d, "run": f"run{3 * s + d}", "unit": u, "rate": 10.0 * s + d + u}
            for s in range(4) for d in range(3) for u in (1, 2)]
    t = TableData.from_records(runs, ids=["Seed", "SD", "run", "unit"])
    text, mixed = averaging_note(t, "Seed", ["SD"])
    assert "unit" in text and "run" not in text and not mixed
    assert "run is mixed" in averaging_note(t, "Seed", [])[0].replace("<b>", "").replace("</b>", "")
    t = TableData.from_records([r | {"b": -r["rate"]} for r in runs], ids=["Seed", "SD", "run", "unit"])
    df, _, _, _ = run("Pearson correlation", {"x": [t]}, x_values=["rate"], y_values=["b"], split=["SD"], sample="Seed")
    assert "One sample = one Seed (2 rows averaged into 1 per Seed: unit)." in df["conclusion"][0]


def test_refusals():
    t = [rec(v, v) for v in X]
    for inputs, kw, words in (
            ({"x": t, "y": [rate(1)]}, {}, "5 input(s) in x but 1 in y"),
            ({"x": t[:2]}, {}, "at least 3 samples"),
            ({"x": t}, {"y_values": ["power"]}, "same value"),
            ({"x": t, "y": [rate(v) for v in Y]}, {"y_values": ["rate"], "sample": "each row"}, "same table"),
            ({}, {}, "connect result tables to x")):
        try:
            run("Pearson correlation", inputs, **({"x_values": ["power"], "y_values": ["width"]} | kw))
            raise AssertionError(f"accepted: {words}")
        except ValueError as e:
            assert words in str(e), e


def test_describe_has_the_values_worked_out_by_hand():
    # 1, 2, 3, 4, 7: mean 3.4, squares from it 21.2, SD √(21.2 / 4); t(0.975, 4) = 2.776445
    df, samples, _, out = run("Describe", {"in": [rec(v, 1) for v in X]}, values=["power"], split=["band"])
    row, sd = df.set_index("band").loc["Theta"], np.sqrt(5.3)
    expected = {"n": 5, "mean": 3.4, "SD": sd, "SEM": sd / np.sqrt(5), "95% CI low": 3.4 - 2.776445 * sd / np.sqrt(5),
                "95% CI high": 3.4 + 2.776445 * sd / np.sqrt(5), "median": 3, "Q1": 2, "Q3": 4, "min": 1, "max": 7}
    for k, v in expected.items():
        assert np.isclose(row[k], v), (k, row[k], v)
    assert len(samples) == 10 and out["out"].ids == ["band", "variable"] and out["out"].history[-1]["op"] == "Describe"


def test_describe_counts_the_samples_chosen():
    tables = [rate(v) for v in X]
    assert run("Describe", {"in": tables})[0]["n"].tolist() == [5]                       # all values, each input
    assert run("Describe", {"in": tables}, sample="unit")[0]["n"].tolist() == [15]
    df, _, msgs, _ = run("Describe", {"in": tables[:1]})
    assert df["n"][0] == 1 and np.isnan(df["SD"][0]) and any("only 1 sample" in m for m in msgs)
    holes = TableData.from_records([{"unit": u, "v": v} for u, v in ((1, 1.0), (2, None), (3, 3.0))], ids=["unit"])
    df, _, _, _ = run("Describe", {"in": [holes]}, sample="each row")
    assert df["n"][0] == 2 and df["mean"][0] == 2


def test_the_windows_offer_the_columns_of_their_inputs():
    w = main_window()
    try:
        gens, specs = [], []
        for i in range(3):
            gens.append(w.add_processor("Signal generator", QPointF(0, 150 * i)))
            gens[i].set_params(type(gens[i].params)(seed=i, duration=2.0, fs=1000.0))
            specs.append(w.add_processor("Spectral analysis", QPointF(250, 150 * i)))
            w.graph.connect(gens[i], "out", specs[i], "in")
        rel, des = w.add_processor("Pearson correlation", QPointF(500, 0)), w.add_processor("Describe", QPointF(500, 300))
        win, dwin = w.open_viewer(rel), w.open_viewer(des)
        assert not win.guide.isHidden() and not dwin.guide.isHidden()
        for i, s in enumerate(specs, 1):
            w.graph.connect(s, "bands", rel, f"x{i}")
            w.graph.connect(s, "bands", des, f"in{i}")
        assert pump(lambda: win.inputs.rowCount() == 3 and dwin.inputs.rowCount() == 3, timeout=30)
        items = lambda c: [c.item(i).text() for i in range(c.count())]
        assert items(win.controls["x_values"]) == items(win.controls["y_values"]) == ["power", "relative"]
        assert items(win.controls["split"]) == ["channel", "band"]
        sample = win.controls["sample"]
        assert [sample.itemText(i) for i in range(sample.count())] == ["each input", "channel", "band", "each row"]
        win.set_field("x_values", ["power"])
        win.set_field("y_values", ["relative"])
        win.set_field("split", ["band"])
        dwin.set_field("split", ["band"])
        assert pump(lambda: len(win.result.tests) == 6 and [len(t["groups"]) for t in dwin.result.tests] == [6, 6],
                    timeout=30)
        assert win.guide.isHidden() and "channel" in win.notes.text() and "mixed" not in win.notes.text()
        assert len(win.result.tests[0]["points"]) == 3
        win.close()
        dwin.close()
    finally:
        close_window(w)
