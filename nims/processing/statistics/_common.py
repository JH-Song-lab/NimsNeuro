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
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from nims.data import TableData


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


def result(table: TableData, df: pd.DataFrame, step: dict) -> TableData:
    return TableData(df=df, source=dict(table.source), history=list(table.history) + [step])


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


def r_label(r: float) -> str:
    if r is None or not np.isfinite(r):
        return "n/a"
    a = abs(r)
    return "negligible" if a < 0.1 else "weak" if a < 0.3 else "moderate" if a < 0.5 else "strong"


def fmt(v, digits=3) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    return f"{v:.{digits}g}"
