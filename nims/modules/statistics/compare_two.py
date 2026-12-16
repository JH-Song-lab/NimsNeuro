"""Block: Compare two groups — t-test / Mann-Whitney U (independent) or paired t-test / Wilcoxon.

Pick in the editor window (double-click the block): the value column(s), the column that says which
group a row belongs to, the two groups (A and B) and the test:

    Welch t-test           independent groups, unequal variances allowed (good default)
    Student t-test         independent groups, equal variances assumed
    Mann-Whitney U         independent groups, no normality assumed (compares ranks)
    Paired t-test          the same subjects measured twice (needs a pairing column, e.g. animal)
    Wilcoxon signed-rank   paired, no normality assumed

Paired tests match the rows of A and B by the pairing column (rows with an id in only one group are
left out, with a warning); without a pairing column, rows are paired in table order.

Output: one row per value column with n, means, SDs, medians, difference (B − A), the test statistic,
df, p, Cohen's d (independent: pooled SD; paired: d_z = mean difference / SD of differences), its size
in words, "significant" (p < alpha) and a plain-language conclusion. All tests are two-sided.

Several value columns = several tests at once. "Correct for several tests" (default None) then adds
"p (corrected)" and "significant (corrected)" (Bonferroni, Holm, FDR Benjamini-Hochberg or
Benjamini-Yekutieli over the rows of the result), and the conclusions use the corrected p.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from nims.api import TableData, param, processor, result_dict, warn
from nims.modlib.internal.statistics.common import (CORRECTIONS, Field, NO_CORRECTION, add_correction, adjust_p,
                                                    as_text, check_columns, correction_field, correction_note,
                                                    d_label, fmt, get_table, levels, load_list, need, numbers,
                                                    result, short_list, significant, verdict)

BLOCK_NAME = "Compare two groups"
WHERE = BLOCK_NAME
INDEPENDENT = ["Welch t-test", "Student t-test", "Mann-Whitney U"]
PAIRED = ["Paired t-test", "Wilcoxon signed-rank"]
TESTS = INDEPENDENT + PAIRED
RANK_TESTS = {"Mann-Whitney U", "Wilcoxon signed-rank"}


@dataclass
class CompareTwoParams:
    values: str = param("", label="Value columns", hidden=True)
    group: str = param("", label="Group column", hidden=True)
    group_a: str = param("", label="Group A", hidden=True)
    group_b: str = param("", label="Group B", hidden=True)
    test: str = param("Welch t-test", label="Test", choices=TESTS, hidden=True)
    pair_by: str = param("", label="Pairing column", hidden=True)
    alpha: float = param(0.05, label="Alpha", min=0.0001, max=0.5, hidden=True)
    # view-only while None: blocks saved before the option existed keep their result key
    correction: str = param(NO_CORRECTION, label="Multiple-test correction", choices=CORRECTIONS, hidden=True,
                            view=lambda p: p.correction == NO_CORRECTION)


def _paired(p) -> bool:
    return p.test in PAIRED


FORM = [
    Field("values", "Values to compare", "columns", numeric=True,
          help="Number column(s) to compare between the two groups (one result row each)."),
    Field("group", "Group column", "column", help="Column that says which group a row belongs to."),
    Field("group_a", "Group A", "level", depends="group", optional=True,
          help="First group (automatic = first value in the table)."),
    Field("group_b", "Group B", "level", depends="group", optional=True,
          help="Second group (automatic = second value in the table)."),
    Field("test", "Test", "choice", choices=TESTS,
          help="Independent groups: Welch t-test (default), Student t-test, Mann-Whitney U (no normality assumed).\n"
               "Same subjects measured twice: Paired t-test, Wilcoxon signed-rank."),
    Field("pair_by", "Pair rows by", "column", optional=True, show_if=_paired,
          help="Column that identifies the subject (e.g. animal). (none) = pair rows in table order."),
    Field("alpha", "Significance level", "number", min=0.0001, max=0.5, decimals=4,
          help="A difference is called significant when p is below this value (usually 0.05)."),
    correction_field(),
]


def describe(p: CompareTwoParams) -> list[tuple[str, str]]:
    vals = load_list(p.values)
    a, b = p.group_a or "auto", p.group_b or "auto"
    return [("values", short_list(vals) if vals else "(choose)"),
            ("groups", f"{p.group}: {a} vs {b}" if p.group else "(choose)"),
            ("test", p.test + ("" if p.correction == NO_CORRECTION else f", {p.correction}"))]


def choose_groups(p: CompareTwoParams, labels: pd.Series) -> tuple[str, str]:
    found = levels(labels)
    a, b = p.group_a, p.group_b
    for g in (a, b):
        if g and g not in found:
            raise ValueError(f"{WHERE}: group '{g}' is not in column '{p.group}'. Values: {short_list(found, 10)}")
    rest = [g for g in found if g not in (a, b)]
    if not a:
        a = rest.pop(0) if rest else ""
    if not b:
        b = rest.pop(0) if rest else ""
    if not a or not b or a == b:
        raise ValueError(f"{WHERE}: column '{p.group}' needs two different groups (found: {short_list(found, 10)}).")
    if (not p.group_a or not p.group_b) and len(found) > 2:
        warn(f"{WHERE}: '{p.group}' has {len(found)} groups; comparing '{a}' and '{b}'. "
             f"Choose the groups in the editor, or use 'Compare 3+ groups'.")
    return a, b


def pair_up(df, col, labels, a, b, pair_by):
    """Values of A and B for the same subjects (two aligned arrays)."""
    va, vb = numbers(df, col, WHERE)[labels == a], numbers(df, col, WHERE)[labels == b]
    if not pair_by:
        if len(va) != len(vb):
            raise ValueError(f"{WHERE}: a paired test needs the same number of rows in both groups "
                             f"({a}: {len(va)}, {b}: {len(vb)}). Choose a 'Pair rows by' column (e.g. animal).")
        pairs = pd.DataFrame({"a": va.to_numpy(), "b": vb.to_numpy()})
    else:
        ids = as_text(df[pair_by])
        sa, sb = pd.Series(va.to_numpy(), index=ids[labels == a]), pd.Series(vb.to_numpy(), index=ids[labels == b])
        no_id = int(pd.isna(sa.index).sum() + pd.isna(sb.index).sum())
        if no_id:   # a row without a pairing id has no partner (two missing ids are not the same subject)
            sa, sb = sa[~pd.isna(sa.index)], sb[~pd.isna(sb.index)]
            warn(f"{WHERE}: {no_id} row(s) have no '{pair_by}' value and were left out")
        for g, s in ((a, sa), (b, sb)):
            dup = s.index[s.index.duplicated()].unique()
            if len(dup):
                raise ValueError(f"{WHERE}: '{pair_by}' value {short_list(dup)} appears more than once in group '{g}'. "
                                 f"Average the repeats first (Descriptive summary), or pick another pairing column.")
        pairs = pd.concat({"a": sa, "b": sb}, axis=1, join="inner")
        lost = len(sa) + len(sb) - 2 * len(pairs)
        if lost:
            warn(f"{WHERE}: {lost} row(s) have no partner in the other group (by '{pair_by}') and were left out")
    before = len(pairs)
    pairs = pairs.dropna()
    if len(pairs) < before:
        warn(f"{WHERE}: {before - len(pairs)} pair(s) with a missing value were left out")
    return pairs["a"].to_numpy(float), pairs["b"].to_numpy(float)


def compare(xa: np.ndarray, xb: np.ndarray, test: str) -> tuple[float, float, float, float]:
    """(statistic, df, p, Cohen's d) for two samples (paired tests: aligned arrays)."""
    na, nb = len(xa), len(xb)
    if na < 2 or nb < 2:
        raise ValueError(f"{WHERE}: each group needs at least 2 values (have {na} and {nb}).")
    if test in PAIRED:
        diff = xb - xa
        sd = np.std(diff, ddof=1)
        d = float(np.mean(diff) / sd) if sd > 0 else float("nan")
        if test == "Paired t-test":
            r = stats.ttest_rel(xb, xa)
            return float(r.statistic), float(na - 1), float(r.pvalue), d
        if np.all(diff == 0):
            raise ValueError(f"{WHERE}: Wilcoxon test: every pair has the same value in A and B.")
        r = stats.wilcoxon(xb, xa)
        return float(r.statistic), float("nan"), float(r.pvalue), d
    sp = np.sqrt(((na - 1) * np.var(xa, ddof=1) + (nb - 1) * np.var(xb, ddof=1)) / (na + nb - 2))
    d = float((np.mean(xb) - np.mean(xa)) / sp) if sp > 0 else float("nan")
    if test == "Mann-Whitney U":
        r = stats.mannwhitneyu(xa, xb, alternative="two-sided")
        return float(r.statistic), float("nan"), float(r.pvalue), d
    r = stats.ttest_ind(xb, xa, equal_var=test == "Student t-test")
    df = getattr(r, "df", na + nb - 2)
    return float(r.statistic), float(df), float(r.pvalue), d


def conclusion(var, a, b, xa, xb, test, p, d, alpha, note: str = "") -> str:
    use_median = test in RANK_TESTS
    stat = np.median if use_median else np.mean
    word = "median" if use_median else "mean"
    ma, mb = float(stat(xa)), float(stat(xb))
    head = (f"{note}, " if note else "") + f"{verdict(p, alpha)}: "
    if significant(p, alpha):
        direction = "higher" if mb > ma else "lower"
        text = (f"{var} is {direction} in {b} ({word} {fmt(mb)}) than in {a} ({word} {fmt(ma)})")
    else:
        text = (f"no evidence that {var} differs between {a} ({word} {fmt(ma)}) and {b} ({word} {fmt(mb)})")
    return head + text + f"; {d_label(d)} effect (d = {fmt(d, 2)})."


@processor(BLOCK_NAME, inputs={"in": TableData}, outputs={"out": TableData}, params=CompareTwoParams,
           window=BLOCK_NAME, describe=describe)
def compare_two(p: CompareTwoParams, **inputs) -> TableData:
    """Compare a value between two groups: t-test (Welch / Student), Mann-Whitney U, paired t-test or Wilcoxon,
    with Cohen's d and a plain-language conclusion. Open the block (Edit…) to choose columns."""
    t = get_table(inputs, WHERE)
    df = t.df
    if p.test not in TESTS:
        raise ValueError(f"{WHERE}: unknown test '{p.test}'. Use one of: {', '.join(TESTS)}")
    group = need(p.group, "group column", WHERE)
    values = load_list(p.values)
    if not values:
        need("", "value column(s)", WHERE)
    pair_by = p.pair_by if _paired(p) else ""
    check_columns(df, [group] + values + ([pair_by] if pair_by else []), WHERE)
    labels = as_text(df[group])
    a, b = choose_groups(p, labels)
    rows, samples = [], []
    for col in values:
        if _paired(p):
            xa, xb = pair_up(df, col, labels, a, b, pair_by)
        else:
            v = numbers(df, col, WHERE)
            xa, xb = v[labels == a].dropna().to_numpy(), v[labels == b].dropna().to_numpy()
        stat, dof, pv, d = compare(xa, xb, p.test)
        samples.append((col, xa, xb, pv, d))
        rows.append({
            "variable": col, "group A": a, "group B": b, "n A": len(xa), "n B": len(xb),
            "mean A": float(np.mean(xa)), "mean B": float(np.mean(xb)),
            "SD A": float(np.std(xa, ddof=1)), "SD B": float(np.std(xb, ddof=1)),
            "median A": float(np.median(xa)), "median B": float(np.median(xb)),
            "difference (B - A)": float(np.mean(xb) - np.mean(xa)),
            "test": p.test, "statistic": stat, "df": dof, "p": pv, "Cohen's d": d, "effect size": d_label(d),
            "significant": "yes" if significant(pv, p.alpha) else "no",
        })
    # the conclusion uses the corrected p when the rows are corrected for several tests
    shown = adjust_p([s[3] for s in samples], p.correction)
    note = correction_note(p.correction, int(np.isfinite(shown).sum()))
    for row, (col, xa, xb, _, d), pc in zip(rows, samples, shown):
        row["conclusion"] = conclusion(col, a, b, xa, xb, p.test, float(pc), d, p.alpha, note)
    out = add_correction(pd.DataFrame(rows), p.correction, p.alpha)
    return result(t, out, {"op": BLOCK_NAME, **result_dict(p)}, ids=["variable"])
