"""Block: Correct p-values — multiple-comparison correction of the p column of any table.

When many tests are made at once (one per channel, per frequency band, per unit …), some p-values fall
below 0.05 by chance alone. This block corrects them together. Pick in the editor window:

    p column               the column with the p-values (automatic = the column named "p", else "p_value" /
                           "p-value" / "pvalue" / "p value", as Granger causality and Phase-amplitude coupling
                           write it). A table that only has already adjusted p-values (a post-hoc test's
                           "p (adjusted)") is refused: correcting them again would be a double correction.
    Method                 Bonferroni   p × number of tests (strict, simple)
                           Holm         step-down Bonferroni: the same guarantee (family-wise error),
                                        never less powerful (recommended when every test matters)
                           FDR (Benjamini-Hochberg)  controls the expected share of false discoveries
                                        among the significant tests (good for many tests, e.g. channels)
                           FDR (Benjamini-Yekutieli) FDR that also holds for strongly dependent tests
    Correct separately per optional columns: each combination of their values is its own family of
                           tests (e.g. per "variable", so every measure is corrected over its channels)
    Significance level     alpha

Output: the input table with "p (corrected)" and "significant (corrected)" added after the p column
(after its "significant" column when there is one). Missing p-values stay missing and do not count as
tests. A "conclusion" column of the input (written from the uncorrected p) is renamed
"conclusion (uncorrected p)".

The test blocks (Compare two groups, Compare 3+ groups, Correlation) have the same choice built in
("Correct for several tests") for the rows of their own result; use this block for any other table,
or to correct the rows of several results together after joining them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from nims.framework.core.params import param, to_dict
from nims.framework.core.registry import processor
from nims.framework.datatype import TableData

from ._common import (CORRECTIONS, HOLM, NO_CORRECTION, Field, add_correction, check_columns, get_table, load_list,
                      result, short_list)

BLOCK_NAME = "Correct p-values"
AUTO_P = ("p", "p_value", "p-value", "pvalue", "p value")         # tried in this order when no column is chosen
ADJUSTED = ("p (adjusted)", "p (corrected)", "p_adj", "p_adjusted", "p_corrected")
WHERE = BLOCK_NAME
METHODS = [m for m in CORRECTIONS if m != NO_CORRECTION]


@dataclass
class CorrectPParams:
    p_column: str = param("", label="p column", hidden=True)
    method: str = param(HOLM, label="Method", choices=METHODS, hidden=True)
    by: str = param("", label="Correct separately per", hidden=True)
    alpha: float = param(0.05, label="Alpha", min=0.0001, max=0.5, hidden=True)


FORM = [
    Field("p_column", "p column", "column", numeric=True, optional=True,
          help="Column with the p-values. (none) = the column named 'p' (or p_value / p-value / pvalue)."),
    Field("method", "Method", "choice", choices=METHODS,
          help="Bonferroni: p × number of tests (strict). Holm: same guarantee, less strict (recommended).\n"
               "FDR (Benjamini-Hochberg): controls the share of false discoveries (many tests, e.g. channels).\n"
               "Benjamini-Yekutieli: FDR for strongly dependent tests."),
    Field("by", "Correct separately per (optional)", "columns",
          help="Each combination of these columns' values is corrected on its own, e.g. per measure. "
               "None ticked = all rows together."),
    Field("alpha", "Significance level", "number", min=0.0001, max=0.5, decimals=4,
          help="A test is called significant when its corrected p is below this value (usually 0.05)."),
]


def describe(p: CorrectPParams) -> list[tuple[str, str]]:
    by = load_list(p.by)
    return [("p", p.p_column or "auto"), ("method", p.method), ("per", short_list(by) if by else "(all rows)")]


def auto_p_column(df) -> str:
    """The p column used when none is chosen: the first of AUTO_P the table has (case does not matter)."""
    by_lower = {str(c).lower(): c for c in df.columns}
    return next((by_lower[n] for n in AUTO_P if n in by_lower), "")


@processor(BLOCK_NAME, inputs={"in": TableData}, outputs={"out": TableData}, params=CorrectPParams,
           category="Statistics", window="Statistics form", describe=describe)
def correct_p(p: CorrectPParams, **inputs) -> TableData:
    """Correct the p-values of a table for multiple comparisons (Bonferroni, Holm, FDR Benjamini-Hochberg or
    Benjamini-Yekutieli), optionally separately per group. Open the block (Edit…) to choose the column."""
    t = get_table(inputs, WHERE)
    df = t.df
    if p.method not in METHODS:
        raise ValueError(f"{WHERE}: unknown method '{p.method}'. Use one of: {', '.join(METHODS)}")
    col = p.p_column or auto_p_column(df)
    if col not in df.columns:
        adjusted = [c for c in df.columns if str(c).lower() in ADJUSTED]
        if not p.p_column and adjusted:
            raise ValueError(f"{WHERE}: the table only has already adjusted p-values ('{adjusted[0]}', e.g. a post-hoc "
                             f"test's): correcting them again would be a double correction. Connect a table of "
                             f"uncorrected p-values, or choose a column in the editor (Edit…).")
        raise ValueError(f"{WHERE}: the table has no column '{col or 'p'}'. Choose the p column in the editor (Edit…).")
    by = load_list(p.by)
    check_columns(df, by, WHERE)
    if col in by:
        raise ValueError(f"{WHERE}: the p column '{col}' cannot also be a 'correct separately per' column.")
    pv = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
    finite = pv[np.isfinite(pv)]
    if len(finite) == 0:
        raise ValueError(f"{WHERE}: column '{col}' has no p-values (numbers).")
    if np.any((finite < 0) | (finite > 1)):
        raise ValueError(f"{WHERE}: column '{col}' has values outside 0..1, so it is not a p-value column.")
    out = add_correction(df, p.method, p.alpha, p_col=col, by=by or None)
    if "conclusion" in out.columns:
        out = out.rename(columns={"conclusion": "conclusion (uncorrected p)"})
    return result(t, out, {"op": BLOCK_NAME, **to_dict(p)})
