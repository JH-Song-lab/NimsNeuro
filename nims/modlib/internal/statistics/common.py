"""Shared helpers of the Statistics blocks (Qt-free).

Form fields
    Each block module declares FORM = [Field(...), ...]: the controls of its editor window, filled
    from the input table (column names, values of a column). Field kinds:
        "column"   one column (drop-down); numeric=True lists only number columns; optional=True adds "(none)"
        "columns"  several columns (check list), stored as a JSON list
        "level"    one value of the column named by `depends` (drop-down, "" = automatic)
        "levels"   several values of the column `depends` (check list, JSON list; empty = all)
        "choice"   one of `choices`;  "number" (min / max / decimals);  "check";  "text"
        "pick_rename"  keep / order / rename columns (JSON list of [column, new name])
    `show_if(params) -> bool` hides a field when it does not apply (e.g. the pairing column).

Column lists are stored as JSON text in hidden str parameters, so any column name (commas, "=") works.

Multiple-comparison correction
    adjust_p(p, method) corrects a set of p-values tested together (one family): Bonferroni, Holm
    (step-down, family-wise error), FDR Benjamini-Hochberg or Benjamini-Yekutieli (false discovery
    rate; BY also holds under any dependence). add_correction(df, ...) adds the columns
    "p (corrected)" and "significant (corrected)" to a result table. Used by the test blocks (rows of
    one result = one family) and the "Correct p-values" block (any table).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from nims.api import TableData


@dataclass
class Field:
    name: str
    label: str
    kind: str
    numeric: bool = False
    optional: bool = False
    depends: str = ""
    choices: list | None = None
    min: float | None = None
    max: float | None = None
    decimals: int = 3
    help: str = ""
    show_if: Callable | None = None
    role: str = ""          # "column(s)" of an input table's role only: "value" / "id" (group-comparison blocks)
    none_label: str = ""    # text of the empty choice of an optional column ("(none)" when not given)


# column lists -----------------------------------------------------------------------------------
def load_list(text) -> list:
    """JSON list text -> list ("" -> []). Plain "a, b" text is accepted too (typed by hand)."""
    text = str(text or "").strip()
    if not text:
        return []
    try:
        v = json.loads(text)
    except ValueError:
        return [s.strip() for s in text.split(",") if s.strip()]
    if isinstance(v, list):
        return [x if isinstance(x, list) else str(x) for x in v]
    return [str(v)]


def dump_list(values) -> str:
    return json.dumps(list(values), ensure_ascii=False) if values else ""


def short_list(values, n=3) -> str:
    values = [str(v) for v in values]
    return ", ".join(values[:n]) + (f" +{len(values) - n}" if len(values) > n else "")


# tables -----------------------------------------------------------------------------------------
def get_table(inputs: dict, where: str) -> TableData:
    t = inputs.get("in")
    if not isinstance(t, TableData):
        raise ValueError(f"{where}: the input must be a table (e.g. a measurement or statistics result).")
    if t.n_rows == 0:
        raise ValueError(f"{where}: the input table has no rows.")
    return t


def check_columns(df: pd.DataFrame, cols, where: str):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{where}: column {', '.join(repr(c) for c in missing)} is not in the table. "
                         f"Columns: {short_list(df.columns, 12)}. Choose columns in the editor (Edit…).")


def need(value: str, what: str, where: str) -> str:
    if not value:
        raise ValueError(f"{where}: choose the {what} in the editor (double-click the block).")
    return value


def numbers(df: pd.DataFrame, col: str, where: str) -> pd.Series:
    """Column as floats (text that is not a number becomes missing)."""
    s = pd.to_numeric(df[col], errors="coerce")
    if s.notna().sum() == 0:
        raise ValueError(f"{where}: column '{col}' has no numbers.")
    return s.astype(float)


def numeric_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]


def levels(series: pd.Series) -> list[str]:
    """Distinct values of a column as text, in order of appearance (missing values left out)."""
    return list(dict.fromkeys(str(v) for v in series.dropna()))


def as_text(series: pd.Series) -> pd.Series:
    return series.map(lambda v: None if v is None or (isinstance(v, float) and math.isnan(v)) else str(v))


def result(table: TableData, df: pd.DataFrame, step: dict, ids=None, info=None, rename=None) -> TableData:
    """The block's output table: source and history of the input (+ step). Column roles: with `ids` / `info`,
    those (a new kind of table, e.g. test results; other columns guessed); else the input's roles of the
    columns kept (`rename`: old -> new name)."""
    if ids is None and info is None:
        return table.with_df(df, step, rename=rename)
    return TableData.from_columns(df, ids=ids, info=info, source=dict(table.source),
                                  history=list(table.history) + [step])


# wording ----------------------------------------------------------------------------------------
def p_text(p: float) -> str:
    if p is None or not np.isfinite(p):
        return "p = n/a"
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.3f}" if p >= 0.01 else f"p = {p:.4f}"


def significant(p: float, alpha: float) -> bool:
    return bool(p is not None and np.isfinite(p) and p < alpha)


def verdict(p: float, alpha: float) -> str:
    """ "p = 0.012 < 0.05 → significant" / "p = 0.34 ≥ 0.05 → not significant"."""
    if p is None or not np.isfinite(p):
        return "p could not be computed"
    if significant(p, alpha):
        return f"{p_text(p)} → significant" if p < 0.001 <= alpha else f"{p_text(p)} < {alpha:g} → significant"
    return f"{p_text(p)} ≥ {alpha:g} → not significant"


def d_label(d: float) -> str:
    """Cohen's d size in words (Cohen 1988)."""
    if d is None or not np.isfinite(d):
        return "n/a"
    a = abs(d)
    return "negligible" if a < 0.2 else "small" if a < 0.5 else "medium" if a < 0.8 else "large"


def rank_r_label(r: float) -> str:
    """Size of a rank-biserial correlation in words (0.1 / 0.3 / 0.5, as Cohen's r)."""
    if r is None or not np.isfinite(r):
        return "n/a"
    a = abs(r)
    return "negligible" if a < 0.1 else "small" if a < 0.3 else "medium" if a < 0.5 else "large"


def r_label(r: float) -> str:
    if r is None or not np.isfinite(r):
        return "n/a"
    a = abs(r)
    return "negligible" if a < 0.1 else "weak" if a < 0.3 else "moderate" if a < 0.5 else "strong"


def fmt(v, digits=3) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    return f"{v:.{digits}g}"


# multiple-comparison correction ---------------------------------------------------------------------
NO_CORRECTION, BONFERRONI, HOLM = "None", "Bonferroni", "Holm"
FDR_BH, FDR_BY = "FDR (Benjamini-Hochberg)", "FDR (Benjamini-Yekutieli)"
CORRECTIONS = [NO_CORRECTION, BONFERRONI, HOLM, FDR_BH, FDR_BY]
CORRECTION_HELP = ("When several tests are made at once (one per row), some come out 'significant' by chance.\n"
                   "Bonferroni: p × number of tests (strict). Holm: same guarantee, less strict (recommended).\n"
                   "FDR (Benjamini-Hochberg): controls the share of false discoveries (good for many tests, "
                   "e.g. channels or frequency bands). Benjamini-Yekutieli: FDR for strongly dependent tests.\n"
                   "Adds the columns 'p (corrected)' and 'significant (corrected)'; the conclusion uses the "
                   "corrected p.")
P_CORRECTED, SIG_CORRECTED = "p (corrected)", "significant (corrected)"


def adjust_p(pvalues, method: str) -> np.ndarray:
    """Corrected p-values of one family of tests (same order; missing / non-finite p stay NaN and do not
    count as tests). Bonferroni: min(1, m·p). Holm: step-down, running max of (m − i + 1)·p(i).
    Benjamini-Hochberg: step-up, running min of m/i·p(i). Benjamini-Yekutieli: BH × Σ 1/k (k = 1..m).
    Same values as R's p.adjust / statsmodels multipletests."""
    p = np.asarray(pvalues, dtype=float).ravel()
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    q = p[ok]
    m = len(q)
    if method == NO_CORRECTION or m == 0:
        out[ok] = q
        return out
    if method == BONFERRONI:
        adj = np.minimum(1.0, q * m)
    elif method == HOLM:
        order = np.argsort(q, kind="stable")
        steps = np.maximum.accumulate((m - np.arange(m)) * q[order])
        adj = np.empty(m)
        adj[order] = np.minimum(1.0, steps)
    elif method in (FDR_BH, FDR_BY):
        order = np.argsort(q, kind="stable")[::-1]           # largest p first
        scale = np.sum(1.0 / np.arange(1, m + 1)) if method == FDR_BY else 1.0
        ranks = np.arange(m, 0, -1)                           # rank of each p in ascending order
        steps = np.minimum.accumulate(q[order] * m * scale / ranks)
        adj = np.empty(m)
        adj[order] = np.minimum(1.0, steps)
    else:
        raise ValueError(f"Unknown correction '{method}'. Use one of: {', '.join(CORRECTIONS)}")
    out[ok] = adj
    return out


def correction_note(method: str, m: int) -> str:
    """ "Holm-corrected for 3 tests" ("" without correction)."""
    if method == NO_CORRECTION:
        return ""
    name = {FDR_BH: "FDR (Benjamini-Hochberg)", FDR_BY: "FDR (Benjamini-Yekutieli)"}.get(method, method)
    return f"{name}-corrected for {m} test{'s' if m != 1 else ''}"


def add_correction(df: pd.DataFrame, method: str, alpha: float, p_col: str = "p", by=None) -> pd.DataFrame:
    """df with "p (corrected)" and "significant (corrected)" columns (after `p_col`'s "significant" column
    when there is one). `by`: columns whose value combinations are corrected separately (one family each);
    None = the whole table is one family. Without correction (method None) df is returned unchanged."""
    if method == NO_CORRECTION:
        return df
    if method not in CORRECTIONS:
        raise ValueError(f"Unknown correction '{method}'. Use one of: {', '.join(CORRECTIONS)}")
    if p_col in (P_CORRECTED, SIG_CORRECTED):
        raise ValueError(f"'{p_col}' is already corrected: choose the column of the uncorrected p-values.")
    p = pd.to_numeric(df[p_col], errors="coerce").to_numpy(float)
    corrected = np.full(len(df), np.nan)
    families = df.groupby(list(by), sort=False, dropna=False).indices.values() if by else [np.arange(len(df))]
    for rows in families:
        corrected[rows] = adjust_p(p[rows], method)
    sig = ["yes" if significant(v, alpha) else "no" if np.isfinite(v) else "n/a" for v in corrected]
    out = df.drop(columns=[c for c in (P_CORRECTED, SIG_CORRECTED) if c in df.columns])
    cols = list(out.columns)
    at = cols.index("significant") + 1 if "significant" in cols else cols.index(p_col) + 1
    out.insert(at, P_CORRECTED, corrected)
    out.insert(at + 1, SIG_CORRECTED, sig)
    return out


def correction_field(**kw) -> Field:
    """The editor field of the multiple-comparison correction (same in every test block)."""
    kw.setdefault("help", CORRECTION_HELP)
    return Field("correction", "Correct for several tests", "choice", choices=CORRECTIONS, **kw)
