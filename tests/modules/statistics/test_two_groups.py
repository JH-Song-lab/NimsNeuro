"""Statistics ▸ Two groups: t-test and Paired t-test with group-section inputs (numbers checked against scipy), what
one sample is, tests per split value, pairs (by order and changed), refusals, and the editor window (offscreen)."""
import numpy as np
import pandas as pd
from PySide6.QtCore import QPointF
from scipy import stats

from helpers.qt import close_window, main_window, pump
from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.warnings import collect
from nims.framework.datatype import TableData
from nims.modlib.internal.statistics.common import dump_list
from nims.modlib.internal.statistics.groups import dump_map

load_plugins()

BANDS = ["Theta", "Gamma"]


def rec(power_by_band: dict, channels=(1, 2)) -> TableData:
    """A Spectral-analysis-like table: one row per channel × band (power differs a little between channels)."""
    rows = [{"channel": ch, "band": b, "power": v + 0.1 * (ch - 1.5), "relative": v / 10}
            for b, v in power_by_band.items() for ch in channels]
    return TableData.from_records(rows, ids=["channel", "band"])


def run(block, grouped, **settings):
    spec = PROCESSORS[block]
    p = spec.params_cls(**settings)
    with collect() as w:
        out = spec.run(p, {"in": grouped})
    return out, w.messages


def grouped(a_vals, b_vals):
    """Groups of recordings: Theta power = the given value, Gamma power = 1 everywhere."""
    return {g: {f"in{g}.{k}": rec({"Theta": v, "Gamma": 1.0}) for k, v in enumerate(vals, 1)}
            for g, vals in ((1, a_vals), (2, b_vals))}


A, B = [1.0, 1.4, 0.8, 1.2, 1.1], [2.0, 2.6, 1.9, 2.4, 2.2]


def test_t_test_each_input_is_one_sample_and_bands_are_tested_separately():
    out, _ = run("t-test", grouped(A, B), values=dump_list(["power"]), split=dump_list(["band"]))
    res = out["out"].df.set_index("band")
    ref = stats.ttest_ind(B, A, equal_var=False)                   # channels averaged: ±0.05 cancels
    assert np.isclose(res.loc["Theta", "t"], ref.statistic) and np.isclose(res.loc["Theta", "p"], ref.pvalue)
    assert res.loc["Theta", "n A"] == 5 and res.loc["Theta", "n B"] == 5
    assert np.isnan(res.loc["Gamma", "p"]) and "could not be computed" in res.loc["Gamma", "conclusion"]  # all 1.0
    assert "p (corrected)" in res.columns                          # two tests: Holm by default
    assert np.isclose(res.loc["Theta", "p (corrected)"], res.loc["Theta", "p"])   # only one p could be computed
    out2, _ = run("t-test", grouped(A, B), values=dump_list(["power", "relative"]), split=dump_list(["band"]))
    theta = out2["out"].df.query("band == 'Theta'").set_index("variable")
    assert np.isclose(theta.loc["power", "p (corrected)"], min(1, 2 * min(theta["p"])))   # Holm over 2 tests
    s = out["samples"].df
    assert len(s) == 2 * 10 and set(s["group"]) == {"A", "B"} and set(s["input"]) >= {"A 1", "B 5"}
    assert "2 rows averaged into 1 per input: channel" in res.loc["Theta", "conclusion"]


def test_student_variant_and_group_names():
    out, _ = run("t-test", grouped(A, B), values=dump_list(["power"]), split=dump_list(["band"]),
                 variances="Student (equal variances)", group_names=dump_map({"1": "ctrl", "2": "drug"}))
    row = out["out"].df.set_index("band").loc["Theta"]
    ref = stats.ttest_ind(B, A, equal_var=True)
    assert np.isclose(row["t"], ref.statistic) and row["df"] == 8 and row["group A"] == "ctrl"
    assert "higher in drug" in row["conclusion"]


def test_a_column_as_the_sample_counts_every_row_of_it():
    out, _ = run("t-test", grouped(A, B), values=dump_list(["power"]), split=dump_list(["band"]), sample="channel")
    row = out["out"].df.set_index("band").loc["Theta"]
    assert row["n A"] == 10 and row["n B"] == 10                   # 5 inputs × 2 channels


def test_paired_t_test_pairs_by_order_and_by_the_users_pairs():
    g = grouped(A, B)
    out, _ = run("Paired t-test", g, values=dump_list(["power"]), split=dump_list(["band"]))
    row = out["out"].df.set_index("band").loc["Theta"]
    ref = stats.ttest_rel(B, A)
    assert np.isclose(row["t"], ref.statistic) and row["n pairs"] == 5 and row["pairs"].startswith("A 1–B 1")
    # the user pairs A 1 with B 2 and A 2 with B 1
    pairs = dump_map({"in2.1": "2", "in2.2": "1"})
    out, _ = run("Paired t-test", g, values=dump_list(["power"]), split=dump_list(["band"]), pairs=pairs)
    row = out["out"].df.set_index("band").loc["Theta"]
    b = [B[1], B[0]] + B[2:]
    assert np.isclose(row["t"], stats.ttest_rel(b, A).statistic) and "A 1–B 2" in row["pairs"]


def test_paired_with_a_missing_partner_is_warned_and_left_out():
    g = grouped(A, B[:4])
    out, msgs = run("Paired t-test", g, values=dump_list(["power"]), split=dump_list(["band"]))
    assert out["out"].df.set_index("band").loc["Theta", "n pairs"] == 4
    assert any("no partner" in m for m in msgs)


def test_paired_by_channel_matches_the_same_channel():
    g = grouped(A, B)
    out, _ = run("Paired t-test", g, values=dump_list(["power"]), split=dump_list(["band"]), sample="channel")
    assert out["out"].df.set_index("band").loc["Theta", "n pairs"] == 10


def test_refuses_other_kinds_of_tables_and_one_group():
    g = grouped(A, B)
    g[2]["in2.6"] = TableData.from_records([{"unit": 1, "rate": 3.0}], ids=["unit"])
    for bad, words in ((g, "not the same kind"), ({1: grouped(A, B)[1]}, "at least 2 groups")):
        try:
            run("t-test", bad, values=dump_list(["power"]))
            raise AssertionError("accepted")
        except ValueError as e:
            assert words in str(e), e


def test_the_window_names_groups_shows_pairs_and_warns_when_inputs_were_made_differently():
    w = main_window()
    try:
        block = w.add_processor("Paired t-test", QPointF(600, 0))
        srcs = []
        for i, (g, port) in enumerate((("A", "in1.1"), ("B", "in2.1"))):
            gen = w.add_processor("Signal generator", QPointF(0, 200 * i))
            spec = w.add_processor("Spectral analysis", QPointF(250, 200 * i))
            w.graph.connect(gen, "out", spec, "in")
            srcs.append(spec)
        for spec, port in zip(srcs, ("in1.1", "in2.1")):
            out_port = next(p for p, t in spec.outputs().items() if t is TableData)
            w.graph.connect(spec, out_port, block, port)
        p = srcs[1].params
        first = next(f for f in vars(p) if isinstance(getattr(p, f), (int, float)) and not isinstance(getattr(p, f), bool))
        setattr(p, first, getattr(p, first) * 2 + 1)
        srcs[1].set_params(p)
        win = w.open_viewer(block)
        assert pump(lambda: win.table is not None, timeout=20)
        win.set_group_name(1, "pre")
        assert block.group_names()[1] == "pre"
        assert "pair 1: pre 1 ↔ B 1" in win.pairs_note.text()
        assert not win.diff_note.isHidden() and "not made the same way" in win.diff_note.text()
        win.close()
    finally:
        close_window(w)
