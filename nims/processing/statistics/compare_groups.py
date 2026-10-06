"""Block: Compare 3+ groups — one-way ANOVA or Kruskal-Wallis, with post-hoc pairwise comparisons.

Pick in the editor window (double-click the block): the value column(s), the group column, optionally
which groups to include (default: all, in table order), the test and the post-hoc method:

    One-way ANOVA     compares the means (normality assumed); effect size eta² = SS_between / SS_total
    Kruskal-Wallis    compares the ranks (no normality assumed); effect size epsilon² = H / (N − 1)

    Tukey HSD                 every pair, family-wise corrected (scipy.stats.tukey_hsd; ANOVA only —
                              with Kruskal-Wallis, Bonferroni is used instead, with a warning)
    Bonferroni (pairwise)     every pair with Welch t-tests (ANOVA) or Mann-Whitney U (Kruskal-Wallis),
                              p multiplied by the number of pairs (capped at 1)
    None                      no post-hoc table

Outputs:
    out       one row per value column: groups, n, test, statistic, df, p, effect size, conclusion
    posthoc   one row per pair of groups: means, difference (B − A), adjusted p, significant, conclusion
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from nims.core.params import param, to_dict
from nims.core.registry import processor
from nims.core.warnings import warn
from nims.data import TableData

from ._common import (Field, as_text, check_columns, fmt, get_table, levels, load_list, need, numbers, p_text,
                      result, short_list, significant, verdict)

BLOCK_NAME = "Compare 3+ groups"
WHERE = BLOCK_NAME
TESTS = ["One-way ANOVA", "Kruskal-Wallis"]
POSTHOC = ["Tukey HSD", "Bonferroni (pairwise)", "None"]
POSTHOC_COLUMNS = ["variable", "group A", "group B", "mean A", "mean B", "difference (B - A)", "method",
                   "p (adjusted)", "significant", "conclusion"]


@dataclass
class CompareGroupsParams:
    values: str = param("", label="Value columns", hidden=True)
    group: str = param("", label="Group column", hidden=True)
    groups: str = param("", label="Groups", hidden=True)
    test: str = param("One-way ANOVA", label="Test", choices=TESTS, hidden=True)
    posthoc: str = param("Tukey HSD", label="Post-hoc", choices=POSTHOC, hidden=True)
    alpha: float = param(0.05, label="Alpha", min=0.0001, max=0.5, hidden=True)


FORM = [
    Field("values", "Values to compare", "columns", numeric=True,
          help="Number column(s) to compare between the groups (one result row each)."),
    Field("group", "Group column", "column", help="Column that says which group a row belongs to."),
    Field("groups", "Groups to include", "levels", depends="group",
          help="Groups to compare. None ticked = every group in the column."),
    Field("test", "Test", "choice", choices=TESTS,
          help="One-way ANOVA compares means (normal data); Kruskal-Wallis compares ranks (no normality assumed)."),
    Field("posthoc", "Which pairs differ (post-hoc)", "choice", choices=POSTHOC,
          help="Tukey HSD (after ANOVA) or Bonferroni-corrected pairwise tests. Results: 'posthoc' output."),
    Field("alpha", "Significance level", "number", min=0.0001, max=0.5, decimals=4,
          help="A difference is called significant when p is below this value (usually 0.05)."),
]


def describe(p: CompareGroupsParams) -> list[tuple[str, str]]:
    vals, groups = load_list(p.values), load_list(p.groups)
    return [("values", short_list(vals) if vals else "(choose)"),
            ("groups", (f"{p.group}: " + (short_list(groups) if groups else "all")) if p.group else "(choose)"),
            ("test", p.test + ("" if p.posthoc == "None" else f" + {p.posthoc.split(' (')[0]}"))]


def samples_by_group(df, col, labels, groups) -> dict[str, np.ndarray]:
    v = numbers(df, col, WHERE)
    out = {}
    for g in groups:
        x = v[labels == g].dropna().to_numpy(float)
        if len(x) < 2:
            raise ValueError(f"{WHERE}: group '{g}' has {len(x)} value(s) in '{col}'; every group needs at least 2.")
        out[g] = x
    return out


def omnibus(samples: dict, test: str) -> tuple[float, str, float, float, str]:
    """(statistic, df text, p, effect size, effect name)."""
    xs = list(samples.values())
    k, n = len(xs), sum(len(x) for x in xs)
    if test == "One-way ANOVA":
        r = stats.f_oneway(*xs)
        allx = np.concatenate(xs)
        ss_between = sum(len(x) * (np.mean(x) - np.mean(allx)) ** 2 for x in xs)
        ss_total = float(np.sum((allx - np.mean(allx)) ** 2))
        eta2 = ss_between / ss_total if ss_total > 0 else float("nan")
        return float(r.statistic), f"{k - 1}, {n - k}", float(r.pvalue), float(eta2), "eta²"
    r = stats.kruskal(*xs)
    return float(r.statistic), f"{k - 1}", float(r.pvalue), float(r.statistic) / (n - 1), "epsilon²"


def pairwise(samples: dict, test: str, method: str) -> list[tuple[str, str, float]]:
    """[(group A, group B, adjusted p)] for every pair of groups."""
    names = list(samples)
    if method == "Tukey HSD":
        r = stats.tukey_hsd(*samples.values())
        return [(names[i], names[j], float(r.pvalue[i, j])) for i, j in combinations(range(len(names)), 2)]
    pairs = list(combinations(names, 2))
    out = []
    for a, b in pairs:
        if test == "One-way ANOVA":
            pv = stats.ttest_ind(samples[a], samples[b], equal_var=False).pvalue
        else:
            pv = stats.mannwhitneyu(samples[a], samples[b], alternative="two-sided").pvalue
        out.append((a, b, min(1.0, float(pv) * len(pairs))))
    return out


@processor(BLOCK_NAME, inputs={"in": TableData}, outputs={"out": TableData, "posthoc": TableData},
           params=CompareGroupsParams, category="Statistics", window="Statistics form", describe=describe)
def compare_groups(p: CompareGroupsParams, **inputs) -> dict:
    """Compare a value between 3 or more groups: one-way ANOVA or Kruskal-Wallis, then which pairs differ
    (Tukey HSD or Bonferroni). Open the block (Edit…) to choose columns."""
    t = get_table(inputs, WHERE)
    df = t.df
    if p.test not in TESTS:
        raise ValueError(f"{WHERE}: unknown test '{p.test}'. Use one of: {', '.join(TESTS)}")
    if p.posthoc not in POSTHOC:
        raise ValueError(f"{WHERE}: unknown post-hoc method '{p.posthoc}'. Use one of: {', '.join(POSTHOC)}")
    group = need(p.group, "group column", WHERE)
    values = load_list(p.values)
    if not values:
        need("", "value column(s)", WHERE)
    check_columns(df, [group] + values, WHERE)
    labels = as_text(df[group])
    found = levels(labels)
    groups = load_list(p.groups) or found
    unknown = [g for g in groups if g not in found]
    if unknown:
        raise ValueError(f"{WHERE}: group {short_list(unknown)} is not in column '{group}'. "
                         f"Values: {short_list(found, 10)}")
    if len(groups) < 2:
        raise ValueError(f"{WHERE}: at least 2 groups are needed (column '{group}' has {short_list(found, 10)}).")
    if len(groups) == 2:
        warn(f"{WHERE}: only 2 groups — 'Compare two groups' gives the same answer with an effect size")
    method = p.posthoc
    if method == "Tukey HSD" and p.test == "Kruskal-Wallis":
        warn(f"{WHERE}: Tukey HSD assumes normal data; using Bonferroni-corrected Mann-Whitney tests "
             f"after Kruskal-Wallis")
        method = "Bonferroni (pairwise)"

    rows, post = [], []
    for col in values:
        samples = samples_by_group(df, col, labels, groups)
        stat, dof, pv, eff, eff_name = omnibus(samples, p.test)
        sig = significant(pv, p.alpha)
        what = "means" if p.test == "One-way ANOVA" else "values"
        text = (f"{verdict(pv, p.alpha)}: " +
                (f"the {what} of {col} differ between the groups (see 'posthoc' for which pairs)." if sig
                 else f"no evidence that {col} differs between the groups."))
        rows.append({"variable": col, "groups": ", ".join(groups), "n": int(sum(len(x) for x in samples.values())),
                     "test": p.test, "statistic": stat, "df": dof, "p": pv, "effect size": eff,
                     "effect measure": eff_name, "significant": "yes" if sig else "no", "conclusion": text})
        if method == "None":
            continue
        for a, b, pa in pairwise(samples, p.test, method):
            ma, mb = float(np.mean(samples[a])), float(np.mean(samples[b]))
            if significant(pa, p.alpha):
                text = f"{p_text(pa)} → {b} ({fmt(mb)}) is {'higher' if mb > ma else 'lower'} than {a} ({fmt(ma)})."
            else:
                text = f"{p_text(pa)} → no evidence that {a} and {b} differ."
            if not sig:
                text += " (Overall test not significant: interpret with care.)"
            post.append({"variable": col, "group A": a, "group B": b, "mean A": ma, "mean B": mb,
                         "difference (B - A)": mb - ma, "method": method, "p (adjusted)": pa,
                         "significant": "yes" if significant(pa, p.alpha) else "no", "conclusion": text})
    step = {"op": BLOCK_NAME, **to_dict(p)}
    return {"out": result(t, pd.DataFrame(rows), step),
            "posthoc": result(t, pd.DataFrame(post, columns=POSTHOC_COLUMNS), dict(step, output="posthoc"))}
