"""Multiple-comparison correction: textbook values and the Correct p-values block
(the same option of the test blocks: test_two_groups)."""
import numpy as np
import pandas as pd
from scipy import stats

from nims.framework.core import load_plugins
from nims.framework.core.params import from_dict
from nims.framework.core.registry import PROCESSORS
from nims.framework.datatype import TableData
from nims.modlib.internal.statistics.common import (BONFERRONI, FDR_BH, FDR_BY, HOLM, NO_CORRECTION, P_CORRECTED,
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
    assert spec.category == "Statistics" and spec.window == spec.name
    from nims.framework.core.params import describe
    assert all(f.hidden for f in describe(spec.params_cls))
