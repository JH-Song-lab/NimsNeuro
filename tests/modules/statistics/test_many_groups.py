"""Statistics ▸ 3+ groups: One-way ANOVA, Kruskal-Wallis, Repeated-measures ANOVA and Friedman with their post-hoc pairs
(numbers worked out by hand, counted, or computed another way), subjects that miss a group, refusals and the result view."""
from itertools import combinations, permutations, product

import numpy as np
from scipy import stats

import helpers.qt  # noqa: F401  (offscreen QApplication)
from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.warnings import collect
from nims.framework.datatype import TableData
from nims.modlib.internal.statistics.common import dump_list
from nims.modlib.internal.statistics.groups import dump_map

load_plugins()

A, B, C = [1.0, 2.5, 2.0, 3.5], [2.0, 4.0, 3.0, 7.0, 5.5], [9.0, 6.0, 8.5, 12.0]
X = np.array([[1.0, 3.0, 6.0], [2.0, 2.5, 9.0], [4.0, 6.5, 7.0], [3.0, 5.0, 11.0], [2.5, 2.0, 5.0]])   # subjects × groups


def table(v: float) -> TableData:
    return TableData.from_records([{"channel": c, "v": v + d} for c, d in ((1, -0.5), (2, 0.5))], ids=["channel"])


def run(block, groups, **settings):
    """groups: lists of values, one per group (group 1, 2, …; a dict names the sections)."""
    groups = groups if isinstance(groups, dict) else dict(enumerate(groups, 1))
    spec = PROCESSORS[block]
    with collect() as w:
        out = spec.run(spec.params_cls(values=dump_list(["v"]), **settings),
                       {"in": {g: {f"in{g}.{k}": table(v) for k, v in enumerate(vals, 1)} for g, vals in groups.items()}})
    return out["out"].df.iloc[0], out["posthoc"].df.set_index(["group A", "group B"]), w.messages, out


def holm(p):
    """Holm by its definition: the k-th smallest of m times (m − k + 1), never smaller than the one before."""
    out, last = [0.0] * len(p), 0.0
    for k, i in enumerate(sorted(range(len(p)), key=lambda i: p[i])):
        last = out[i] = min(1.0, max(last, p[i] * (len(p) - k)))
    return out


def test_ordinary_anova_has_the_values_worked_out_by_hand():
    # means 2, 3, 7, all 4: between 3·(4 + 1 + 9) = 42, within 3·2 = 6; F = (42 / 2) / (6 / 6) = 21, eta² = 42 / 48
    row, pairs, _, out = run("One-way ANOVA", [[1, 2, 3], [2, 3, 4], [6, 7, 8]], variances="Ordinary (equal variances)")
    assert np.isclose(row["F"], 21) and (row["df 1"], row["df 2"]) == (2, 6) and np.isclose(row["eta²"], 0.875)
    assert np.isclose(row["p"], stats.f.sf(21, 2, 6)) and row["n per group"] == "3, 3, 3"
    assert all(t.history[-1]["op"] == "One-way ANOVA" for t in out.values())
    # Tukey: q = difference / √(MS within / n)
    for (a, b), d in ((("A", "B"), 1), (("A", "C"), 5), (("B", "C"), 4)):
        assert np.isclose(pairs.loc[(a, b), "p (adjusted)"], stats.studentized_range.sf(d / np.sqrt(1 / 3), 3, 6), atol=1e-6)
        assert np.isclose(pairs.loc[(a, b), "difference of means (B − A)"], d)


def test_welch_anova_and_games_howell_match_other_implementations():
    row, pairs, _, _ = run("One-way ANOVA", [A, B, C])
    ref = stats.f_oneway(A, B, C, equal_var=False)
    assert np.isclose(row["F"], ref.statistic) and np.isclose(row["p"], ref.pvalue)
    for (na, a), (nb, b) in combinations(zip("ABC", (A, B, C)), 2):
        va, vb = np.var(a, ddof=1) / len(a), np.var(b, ddof=1) / len(b)
        q = abs(np.mean(a) - np.mean(b)) / np.sqrt((va + vb) / 2)
        p = stats.studentized_range.sf(q, 3, stats.ttest_ind(a, b, equal_var=False).df)
        assert np.isclose(pairs.loc[(na, nb), "p (adjusted)"], p, atol=1e-6)


def test_kruskal_wallis_and_dunn_have_the_values_worked_out_by_hand():
    # rank sums 6, 15, 24: H = 12 / 90 · (36 + 225 + 576) / 3 − 30 = 7.2; only the 6 orders of the groups out of 1680
    # arrangements are as extreme. Dunn: mean ranks 2, 5, 8, standard error √(7.5 · 2 / 3)
    row, pairs, _, _ = run("Kruskal-Wallis", [[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    assert np.isclose(row["H"], 7.2) and np.isclose(row["p"], 6 / 1680) and np.isclose(row["epsilon²"], 0.9)
    assert row["p method"] == "exact"
    near, far = (2 * stats.norm.sf(d / np.sqrt(5)) for d in (3, 6))
    assert np.isclose(pairs.loc[("A", "C"), "p (adjusted)"], 3 * far)
    assert np.isclose(pairs.loc[("A", "B"), "p (adjusted)"], 2 * near)
    assert np.isclose(pairs.loc[("B", "C"), "p (adjusted)"], 2 * near)


def test_kruskal_wallis_with_ties_counts_every_arrangement():
    xs = [[1, 2], [2, 2, 3], [3, 4, 4]]
    pooled = np.concatenate(xs)
    h = lambda gs: stats.kruskal(*gs).statistic
    hs = []
    for first in combinations(range(8), 2):
        rest = [i for i in range(8) if i not in first]
        for second in combinations(rest, 3):
            hs.append(h([pooled[list(first)], pooled[list(second)], pooled[[i for i in rest if i not in second]]]))
    row, pairs, _, _ = run("Kruskal-Wallis", xs)
    assert len(hs) == 560 and np.isclose(row["H"], h(xs)) and np.isclose(row["p"], np.mean(np.array(hs) >= h(xs) - 1e-9))
    # the tie-corrected variance of Dunn's test is the variance of the ranks themselves
    ranks = np.split(stats.rankdata(pooled), [2, 5])
    var = np.var(np.concatenate(ranks), ddof=1)
    raw = [2 * stats.norm.sf(abs(ranks[i].mean() - ranks[j].mean()) / np.sqrt(var * (1 / len(ranks[i]) + 1 / len(ranks[j]))))
           for i, j in combinations(range(3), 2)]
    assert np.allclose(pairs["p (adjusted)"], holm(raw))


def test_many_samples_use_the_chi_square_p_and_say_so():
    rng = np.random.default_rng(1)
    xs = [list(rng.normal(size=30) + d) for d in (0, 0.3, 0.6)]
    row, _, _, _ = run("Kruskal-Wallis", xs)
    ref = stats.kruskal(*xs)
    assert row["p method"] == "chi-square" and np.isclose(row["p"], ref.pvalue) and np.isclose(row["H"], ref.statistic)


def test_repeated_measures_anova_matches_the_same_test_on_contrasts():
    # with orthonormal contrasts Y of the groups: F = n·|mean Y|² / tr(cov Y), epsilon = tr² / ((k − 1)·tr(cov²))
    row, pairs, _, _ = run("Repeated-measures ANOVA", X.T)
    y = X @ np.array([[1, -1, 0], [1, 1, -2]]).T / np.sqrt([2, 6])
    cov = np.cov(y.T)
    f = len(X) * np.sum(y.mean(axis=0) ** 2) / np.trace(cov)
    eps = np.trace(cov) ** 2 / (2 * np.trace(cov @ cov))
    assert np.isclose(row["F"], f) and np.isclose(row["GG epsilon"], eps) and row["n"] == 5
    assert np.isclose(row["df 1"], 2 * eps) and np.isclose(row["df 2"], 8 * eps)
    assert np.isclose(row["p"], stats.f.sf(f, 2 * eps, 8 * eps))
    assert np.isclose(row["partial eta²"], 2 * f / (2 * f + 8))
    raw = [stats.ttest_rel(X[:, i], X[:, j]).pvalue for i, j in combinations(range(3), 2)]
    assert np.allclose(pairs["p (adjusted)"], holm(raw))
    assert np.allclose(pairs["mean of differences (B − A)"], [np.mean(X[:, j] - X[:, i]) for i, j in combinations(range(3), 2)])


def test_friedman_has_the_values_worked_out_by_hand():
    # 4 subjects with the same order: Q = 12 / (4·3·4) · (16 + 64 + 144) − 48 = 8, W = 1; 6 of the 6⁴ arrangements.
    # Pairs: mean ranks 1, 2, 3, standard error √(3·4 / 24)
    row, pairs, _, _ = run("Friedman", [[1, 5, 2, 7], [2, 6, 4, 9], [30, 8, 9, 10]])
    assert np.isclose(row["Q"], 8) and np.isclose(row["W"], 1) and np.isclose(row["p"], 6 / 6 ** 4)
    near, far = (2 * stats.norm.sf(d / np.sqrt(0.5)) for d in (1, 2))
    assert np.allclose(pairs["p (adjusted)"], [2 * near, 3 * far, 2 * near])
    _, pairs, _, _ = run("Friedman", X.T)                          # changes 2, 0.5, 2.5, 2, −0.5 (medians 2.5 and 3)
    assert np.isclose(pairs.loc[("A", "B"), "median of differences (B − A)"], 2)


def test_friedman_with_ties_counts_every_arrangement():
    x = np.array([[1.0, 1.0, 2.0], [1.0, 3.0, 2.0], [2.0, 3.0, 3.0], [1.0, 2.0, 4.0]])
    q = lambda m: stats.friedmanchisquare(*np.array(m).T).statistic
    qs = [q(m) for m in product(*(list(permutations(r)) for r in x))]
    row, _, _, _ = run("Friedman", x.T)
    assert np.isclose(row["Q"], q(x)) and np.isclose(row["p"], np.mean(np.array(qs) >= q(x) - 1e-9))


def test_pairs_say_which_group_is_higher():
    low, mid, high = [1.0, 2.0, 1.5, 1.2, 1.8, 2.2, 1.1, 1.9], [5.0, 6.2, 5.6, 5.3, 6.4, 7.0, 5.2, 6.1], \
        [15.0, 13.0, 16.5, 14.4, 14.7, 15.2, 12.0, 16.1]
    for block, verb in (("One-way ANOVA", "is"), ("Kruskal-Wallis", "tends to be"),
                        ("Repeated-measures ANOVA", "is"), ("Friedman", "tends to be")):
        for groups, word in (([low, mid, high], "higher"), ([high, mid, low], "lower")):
            row, pairs, _, _ = run(block, groups, group_names=dump_map({"1": "x", "2": "y", "3": "z"}))
            assert row["significant"] == "yes" and row["groups"] == "x, y, z"
            assert f"{verb} {word} in z" in pairs.loc[("x", "z"), "conclusion"], pairs.loc[("x", "z"), "conclusion"]


def test_pairs_of_a_test_that_is_not_significant_say_so():
    row, pairs, _, _ = run("One-way ANOVA", [[1, 2, 3, 4], [2, 3, 1, 5], [3, 2, 4, 2]])
    assert row["significant"] == "no" and all("overall test not significant" in n for n in pairs["note"])
    row, pairs, _, _ = run("One-way ANOVA", [[1, 2, 3], [2, 3, 4], [16, 17, 18]])
    assert row["significant"] == "yes" and set(pairs["note"]) == {""}


def test_a_subject_that_misses_a_group_is_left_out_with_a_warning():
    full = [list(c) for c in X.T]
    for block in ("Repeated-measures ANOVA", "Friedman"):
        row, _, msgs, _ = run(block, [full[0], full[1], full[2][:4]])
        ref, _, _, _ = run(block, X[:4].T)
        assert row["n"] == 4 and np.isclose(row["p"], ref["p"])
        assert any("no partner in every group" in m and "pairs: 5" in m for m in msgs), msgs
        row, _, msgs, _ = run(block, [full[0], full[1], full[2][:4] + [float("nan")]])      # a value is missing
        assert row["n"] == 4 and np.isclose(row["p"], ref["p"]) and any("missing value" in m for m in msgs), msgs


def test_a_test_that_cannot_be_computed_says_why():
    row, pairs, _, _ = run("One-way ANOVA", [[1, 1, 1], [2, 3, 4], [5, 6, 9]])
    assert np.isnan(row["p"]) and "Welch's ANOVA cannot handle" in row["conclusion"] and pairs["p (adjusted)"].isna().all()
    row, _, _, _ = run("One-way ANOVA", [[1, 1, 1], [2, 3, 4], [5, 6, 9]], variances="Ordinary (equal variances)")
    assert np.isfinite(row["p"])
    for block, xs, why in (("Kruskal-Wallis", [[1, 1]] * 3, "all values are the same"),
                           ("Friedman", [[1, 2, 3]] * 3, "same value in all groups"),
                           ("Repeated-measures ANOVA", [[1, 2, 3], [2, 3, 4], [4, 5, 6]], "changes by the same amount")):
        row, _, _, _ = run(block, xs)
        assert np.isnan(row["p"]) and why in row["conclusion"], row["conclusion"]


def test_refusals_and_too_few_samples():
    for groups, kw, words in (([A, B], {}, "use t-test"), ([A], {}, "at least 3 groups"), ([A, B, [1.0]], {}, "at least 2 samples"),
                              ([A, B, C], {"group_names": dump_map({"1": "x", "3": "x"})}, "more than one group is called 'x'")):
        try:
            run("One-way ANOVA", groups, **kw)
            raise AssertionError(f"accepted: {words}")
        except ValueError as e:
            assert words in str(e), e
    for groups in ([[1, 2], [3, 4], [5, 6]], [[1, 4], [2, 5], [3, 6]]):      # at best 6 of 90 arrangements: 0.067
        _, _, msgs, _ = run("Kruskal-Wallis", groups)
        assert any("too few samples" in m and "0.067" in m for m in msgs), msgs
    _, _, msgs, _ = run("Kruskal-Wallis", [[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    assert not msgs


def test_the_result_view_shows_every_group_and_pair():
    from nims.modlib.internal.windows.group_result import GroupResultView
    # section 2 is empty: the groups keep the colours (numbers) of their sections
    _, _, _, out = run("One-way ANOVA", {1: A, 3: B, 4: C})
    view = GroupResultView()
    view.show_result(out["out"], out["samples"], [], ["v"], 0.05, False, "mean", out["posthoc"], {"A": 1, "C": 3, "D": 4})
    test = view.tests[0]
    assert [(g, n) for g, n, *_ in test["groups"]] == [(1, "A"), (3, "C"), (4, "D")]
    assert np.allclose(test["groups"][1][2], B)
    p = out["posthoc"].df["p (adjusted)"]
    assert test["pairs"] == [(0, 1, p[0]), (0, 2, p[1]), (1, 2, p[2])]
    assert [r[1] for r in view.pair_rows()] == ["A – C", "A – D", "C – D"] and len(view.summary_rows()) == 1
