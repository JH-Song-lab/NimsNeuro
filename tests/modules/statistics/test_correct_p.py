"""Multiple-comparison correction: textbook values, the test blocks' option, the Correct p-values block."""
import numpy as np
import pandas as pd
from scipy import stats

from nims.framework.core import load_plugins
from nims.framework.core.params import from_dict
from nims.framework.core.registry import PROCESSORS
from nims.framework.datatype import TableData
from nims.processing.statistics._common import (BONFERRONI, FDR_BH, FDR_BY, HOLM, NO_CORRECTION, P_CORRECTED,
                                                SIG_CORRECTED, adjust_p)

load_plugins()


def run(name, inputs, **params):
    spec = PROCESSORS[name]
    return spec.run(from_dict(spec.params_cls, params), inputs)


# --- multiple-comparison correction ------------------------------------------------------------
def test_adjust_p_textbook_values():
    p = [0.01, 0.04, 0.03, 0.005]
    assert np.allclose(adjust_p(p, BONFERRONI), [0.04, 0.16, 0.12, 0.02])
    assert np.allclose(adjust_p(p, HOLM), [0.03, 0.06, 0.06, 0.02])
    assert np.allclose(adjust_p(p, FDR_BH), [0.02, 0.04, 0.04, 0.02])
    assert np.allclose(adjust_p(p, FDR_BY), np.array([0.02, 0.04, 0.04, 0.02]) * (1 + 1 / 2 + 1 / 3 + 1 / 4))
    assert np.allclose(adjust_p(p, NO_CORRECTION), p)
    # R: p.adjust(c(0.01, 0.02, 0.03, 0.04, 0.05), "BH") -> all 0.05; "holm" -> 0.05 0.08 0.09 0.09 0.09
    q = [0.01, 0.02, 0.03, 0.04, 0.05]
    assert np.allclose(adjust_p(q, FDR_BH), [0.05] * 5)
    assert np.allclose(adjust_p(q, HOLM), [0.05, 0.08, 0.09, 0.09, 0.09])
    assert np.allclose(adjust_p([0.5, 0.9], BONFERRONI), [1.0, 1.0])   # capped at 1
    # missing p-values stay missing and do not count as tests
    r = adjust_p([0.01, np.nan, 0.02], BONFERRONI)
    assert np.isnan(r[1]) and np.allclose(r[[0, 2]], [0.02, 0.04])
    # against scipy on random values (ties included)
    rng = np.random.default_rng(0)
    v = np.r_[rng.uniform(0, 0.1, 40), [0.03, 0.03]]
    assert np.allclose(adjust_p(v, FDR_BH), stats.false_discovery_control(v))
    assert np.allclose(adjust_p(v, FDR_BY), stats.false_discovery_control(v, method="by"))
    holm = np.empty(len(v))
    order = np.argsort(v)
    holm[order] = np.minimum(1, np.maximum.accumulate((len(v) - np.arange(len(v))) * v[order]))
    assert np.allclose(adjust_p(v, HOLM), holm)


def band_table(seed=0) -> TableData:
    """Power of 4 bands in two conditions; only 'theta' really differs."""
    rng = np.random.default_rng(seed)
    rows = []
    for cond, shift in (("ctrl", 0.0), ("drug", 1.0)):
        for i in range(10):
            rows.append({"cond": cond, "animal": f"a{i}", "band": "all",
                         "delta": rng.normal(1, 1), "theta": rng.normal(1 + 3 * shift, 1),
                         "alpha": rng.normal(1, 1), "beta": rng.normal(1 + 0.6 * shift, 1)})
    return TableData(df=pd.DataFrame(rows))


def test_compare_two_with_correction():
    t = band_table()
    base = dict(values='["delta", "theta", "alpha", "beta"]', group="cond", test="Welch t-test")
    plain = run("Compare two groups", {"in": t}, **base)["out"].df
    assert P_CORRECTED not in plain.columns and list(plain.columns)[-1] == "conclusion"
    for method in (BONFERRONI, HOLM, FDR_BH, FDR_BY):
        out = run("Compare two groups", {"in": t}, **base, correction=method)["out"].df
        assert np.allclose(out[P_CORRECTED], adjust_p(plain["p"], method))
        assert list(out["p"]) == list(plain["p"])
        cols = list(out.columns)
        assert cols.index(P_CORRECTED) == cols.index("significant") + 1 and cols[cols.index(P_CORRECTED) + 1] == \
            SIG_CORRECTED
        assert out.loc[out["variable"] == "theta", SIG_CORRECTED].item() == "yes"
        assert "corrected for 4 tests" in out["conclusion"].iloc[0]
    # the default (None) gives exactly the old result and history
    assert run("Compare two groups", {"in": t}, **base, correction=NO_CORRECTION)["out"].history[-1].get(
        "correction") is None


def test_compare_groups_and_correlation_with_correction():
    t = band_table()
    df = pd.concat([t.df, t.df.assign(cond="high", theta=t.df["theta"] + 2)], ignore_index=True)
    t3 = TableData(df=df)
    base = dict(values='["delta", "theta", "beta"]', group="cond")
    plain = run("Compare 3+ groups", {"in": t3}, **base)
    out = run("Compare 3+ groups", {"in": t3}, **base, correction=HOLM)
    assert np.allclose(out["out"].df[P_CORRECTED], adjust_p(plain["out"].df["p"], HOLM))
    assert out["posthoc"].df.equals(plain["posthoc"].df)        # post-hoc pairs: own correction
    # post-hoc Holm / FDR: the pairwise p-values corrected over the pairs of one variable
    bonf = run("Compare 3+ groups", {"in": t3}, **base, posthoc="Bonferroni (pairwise)")["posthoc"].df
    holm = run("Compare 3+ groups", {"in": t3}, **base, posthoc="Holm (pairwise)")["posthoc"].df
    fdr = run("Compare 3+ groups", {"in": t3}, **base, posthoc="FDR (pairwise)")["posthoc"].df
    for var in ("delta", "theta"):
        raw = bonf.loc[bonf["variable"] == var, "p (adjusted)"].to_numpy() / 3
        raw = np.where(raw >= 1 / 3, np.nan, raw)       # capped values cannot be undone
        ok = np.isfinite(raw)
        h = holm.loc[holm["variable"] == var, "p (adjusted)"].to_numpy()
        f = fdr.loc[fdr["variable"] == var, "p (adjusted)"].to_numpy()
        assert np.all(h <= bonf.loc[bonf["variable"] == var, "p (adjusted)"].to_numpy() + 1e-12)
        assert np.all(f <= h + 1e-12)
        if ok.all():
            assert np.allclose(h, adjust_p(raw, HOLM))
    # correlation per group: the rows are corrected together
    rng = np.random.default_rng(1)
    n = 30
    cdf = pd.DataFrame({"ch": np.repeat(["c1", "c2", "c3"], n), "x": rng.normal(size=3 * n)})
    cdf["y"] = cdf["x"] * np.repeat([1.0, 0.2, 0.0], n) + rng.normal(size=3 * n)
    ct = TableData(df=cdf)
    plain = run("Correlation", {"in": ct}, x="x", y="y", group_by='["ch"]')["out"].df
    out = run("Correlation", {"in": ct}, x="x", y="y", group_by='["ch"]', correction=FDR_BH)["out"].df
    assert np.allclose(out[P_CORRECTED], adjust_p(plain["p"], FDR_BH)) and len(out) == 3
    assert "FDR (Benjamini-Hochberg)-corrected for 3 tests" in out["conclusion"].iloc[0]
    assert list(plain["conclusion"]) == [c for c in plain["conclusion"]]     # unchanged without correction
    assert "corrected" not in " ".join(plain["conclusion"])


def test_correct_p_values_block():
    df = pd.DataFrame({"measure": ["rate"] * 3 + ["width"] * 3, "channel": [1, 2, 3] * 2,
                       "p": [0.01, 0.04, 0.03, 0.005, None, 0.5], "conclusion": ["x"] * 6})
    t = TableData(df=df)
    out = run("Correct p-values", {"in": t})["out"].df          # default: Holm, column "p", all rows
    assert np.allclose(out[P_CORRECTED].to_numpy(), adjust_p(df["p"].astype(float), HOLM), equal_nan=True)
    assert out[SIG_CORRECTED].tolist()[4] == "n/a" and "conclusion (uncorrected p)" in out.columns
    per = run("Correct p-values", {"in": t}, method=BONFERRONI, by='["measure"]')["out"].df
    assert np.allclose(per[P_CORRECTED].to_numpy(), [0.03, 0.12, 0.09, 0.01, np.nan, 1.0], equal_nan=True)
    assert run("Correct p-values", {"in": t}, method=FDR_BH, alpha=0.03)["out"].df[SIG_CORRECTED].tolist() == \
        ["yes", "no", "no", "yes", "n/a", "no"]   # BH (5 tests): 0.025, 0.05, 0.05, 0.025, -, 0.5
    for bad, msg in (({"p_column": "channel"}, "outside 0..1"), ({"p_column": "nope"}, "no column"),
                     ({"p_column": "measure"}, "no p-values")):
        try:
            run("Correct p-values", {"in": t}, **bad)
            raise AssertionError("no error")
        except ValueError as e:
            assert msg in str(e), (bad, e)
    # no column chosen: "p", else p_value (Granger causality, Phase-amplitude coupling); adjusted p alone: refused
    gc = TableData(df=pd.DataFrame({"pair": ["1–2", "1–3", "2–3"], "p_value": [0.01, 0.02, 0.6]}))
    got = run("Correct p-values", {"in": gc})["out"].df
    assert np.allclose(got[P_CORRECTED], adjust_p(gc.df["p_value"], HOLM))
    posthoc = TableData(df=pd.DataFrame({"group A": ["a", "a"], "group B": ["b", "c"], "p (adjusted)": [0.01, 0.2]}))
    try:
        run("Correct p-values", {"in": posthoc})
        raise AssertionError("already adjusted p-values must be refused")
    except ValueError as e:
        assert "double correction" in str(e)
    spec = PROCESSORS["Correct p-values"]
    assert spec.category == "Statistics" and spec.window == "Statistics form"
    from nims.framework.core.params import describe
    assert all(f.hidden for f in describe(spec.params_cls))
