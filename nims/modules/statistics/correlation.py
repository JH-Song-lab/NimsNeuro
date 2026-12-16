"""Block: Correlation — Pearson or Spearman correlation between two number columns, optionally per group.

Pick in the editor window (double-click the block): the X and Y columns, the method and optional
"group by" columns (one result row per group). Rows with a missing X or Y are left out.

    Pearson     straight-line relation (r), normal data
    Spearman    any steadily rising / falling relation (rank correlation rho), robust to outliers

Output: group …, x, y, method, n, r, p, strength (|r| < 0.1 negligible, < 0.3 weak, < 0.5 moderate,
else strong), direction, significant (p < alpha) and a plain-language conclusion. Groups with fewer
than 3 rows are skipped with a warning.

Group by = one test per group, i.e. several tests at once. "Correct for several tests" (default None)
then adds "p (corrected)" and "significant (corrected)" (Bonferroni, Holm, FDR Benjamini-Hochberg or
Benjamini-Yekutieli over the rows of the result), and the conclusions use the corrected p.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from nims.api import TableData, param, processor, result_dict, warn
from nims.modlib.internal.statistics.common import (CORRECTIONS, Field, NO_CORRECTION, add_correction, adjust_p,
                                                    check_columns, correction_field, correction_note, fmt,
                                                    get_table, load_list, need, numbers, r_label, result,
                                                    short_list, significant, verdict)

BLOCK_NAME = "Correlation"
WHERE = BLOCK_NAME
OUT_COLUMNS = ["x", "y", "method", "n", "r", "p", "strength", "direction", "significant", "conclusion",
               "p (corrected)", "significant (corrected)"]   # result columns (the last two with a correction)
METHODS = ["Pearson", "Spearman"]


@dataclass
class CorrelationParams:
    x: str = param("", label="X column", hidden=True)
    y: str = param("", label="Y column", hidden=True)
    method: str = param("Pearson", label="Method", choices=METHODS, hidden=True)
    group_by: str = param("", label="Group by", hidden=True)
    alpha: float = param(0.05, label="Alpha", min=0.0001, max=0.5, hidden=True)
    # view-only while None: blocks saved before the option existed keep their result key
    correction: str = param(NO_CORRECTION, label="Multiple-test correction", choices=CORRECTIONS, hidden=True,
                            view=lambda p: p.correction == NO_CORRECTION)


FORM = [
    Field("x", "X column", "column", numeric=True),
    Field("y", "Y column", "column", numeric=True),
    Field("method", "Method", "choice", choices=METHODS,
          help="Pearson: straight-line relation (normal data). Spearman: rank correlation, robust to outliers."),
    Field("group_by", "Group by (optional)", "columns", help="One correlation per group, e.g. per condition."),
    Field("alpha", "Significance level", "number", min=0.0001, max=0.5, decimals=4,
          help="A correlation is called significant when p is below this value (usually 0.05)."),
    correction_field(),
]


def describe(p: CorrelationParams) -> list[tuple[str, str]]:
    groups = load_list(p.group_by)
    out = [("x / y", f"{p.x or '?'} / {p.y or '?'}"), ("method", p.method)]
    if groups:
        out.append(("by", short_list(groups)))
    if p.correction != NO_CORRECTION:
        out.append(("correction", p.correction))
    return out


def correlate(x: np.ndarray, y: np.ndarray, method: str) -> tuple[float, float]:
    if np.all(x == x[0]) or np.all(y == y[0]):
        return float("nan"), float("nan")
    r = stats.pearsonr(x, y) if method == "Pearson" else stats.spearmanr(x, y)
    return float(r.statistic), float(r.pvalue)


def conclusion(xn, yn, r, pv, alpha, note: str = "") -> str:
    if not np.isfinite(r):
        return "cannot be computed: one of the columns has the same value in every row."
    head = f"r = {fmt(r, 2)}, " + (f"{note}, " if note else "") + f"{verdict(pv, alpha)}: "
    if not significant(pv, alpha):
        return head + f"no evidence that {yn} changes with {xn}."
    sign, trend = ("positive", "up") if r > 0 else ("negative", "down")
    return head + f"{r_label(r)} {sign} correlation: when {xn} goes up, {yn} tends to go {trend}."


@processor(BLOCK_NAME, inputs={"in": TableData}, outputs={"out": TableData}, params=CorrelationParams,
           window=BLOCK_NAME, describe=describe)
def correlation(p: CorrelationParams, **inputs) -> TableData:
    """Pearson or Spearman correlation between two columns, optionally per group, with a plain-language
    conclusion. Open the block (Edit…) to choose columns."""
    t = get_table(inputs, WHERE)
    df = t.df
    if p.method not in METHODS:
        raise ValueError(f"{WHERE}: unknown method '{p.method}'. Use Pearson or Spearman.")
    xn, yn = need(p.x, "X column", WHERE), need(p.y, "Y column", WHERE)
    groups = load_list(p.group_by)
    check_columns(df, [xn, yn] + groups, WHERE)
    taken = [g for g in groups if g in OUT_COLUMNS]
    if taken:
        raise ValueError(f"{WHERE}: the group column '{taken[0]}' has the name of a result column "
                         f"({', '.join(OUT_COLUMNS)}). Rename it first (Select columns) or group by another column.")
    data = df[groups].copy() if groups else pd.DataFrame(index=df.index)
    data["__x"], data["__y"] = numbers(df, xn, WHERE), numbers(df, yn, WHERE)
    data = data.dropna(subset=["__x", "__y"])
    parts = list(data.groupby(groups, sort=False, dropna=False)) if groups else [((), data)]
    rows, skipped = [], []
    for key, part in parts:
        key = key if isinstance(key, tuple) else (key,)
        if len(part) < 3:
            skipped.append(" / ".join(map(str, key)) or "table")
            continue
        r, pv = correlate(part["__x"].to_numpy(float), part["__y"].to_numpy(float), p.method)
        rows.append({**dict(zip(groups, key)), "x": xn, "y": yn, "method": p.method, "n": len(part), "r": r, "p": pv,
                     "strength": r_label(r),
                     "direction": ("n/a" if not np.isfinite(r) else "positive" if r > 0
                                   else "negative" if r < 0 else "none"),
                     "significant": "yes" if significant(pv, p.alpha) else "no"})
    if skipped:
        warn(f"{WHERE}: fewer than 3 complete rows, skipped: {short_list(skipped, 5)}")
    if not rows:
        raise ValueError(f"{WHERE}: a correlation needs at least 3 rows with both '{xn}' and '{yn}'.")
    # the conclusion uses the corrected p when the rows (groups) are corrected for several tests
    shown = adjust_p([row["p"] for row in rows], p.correction)
    note = correction_note(p.correction, int(np.isfinite(shown).sum()))
    for row, pc in zip(rows, shown):
        row["conclusion"] = conclusion(xn, yn, row["r"], float(pc), p.alpha, note)
    out = add_correction(pd.DataFrame(rows), p.correction, p.alpha)
    return result(t, out, {"op": BLOCK_NAME, **result_dict(p)}, ids=groups)
