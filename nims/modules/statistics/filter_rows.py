"""Block: Filter rows — keep (or remove) the rows of a table where a column matches a condition.

Pick in the editor window: the column, the condition and the value (the drop-down lists the values of
that column; any value can be typed). Chain several Filter rows blocks for several conditions.

    =  ≠           same / different value (numbers compared as numbers, text as text)
    >  ≥  <  ≤     numbers only
    contains       the text contains the value (not case-sensitive)
    is empty / is not empty      missing values
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from nims.framework.core.params import param, to_dict
from nims.framework.core.registry import processor
from nims.framework.core.warnings import warn
from nims.framework.datatype import TableData

from nims.modlib.internal.statistics.common import Field, as_text, check_columns, get_table, result

BLOCK_NAME = "Filter rows"
WHERE = BLOCK_NAME
OPS = ["=", "≠", ">", "≥", "<", "≤", "contains", "is empty", "is not empty"]
NO_VALUE = {"is empty", "is not empty"}
MODES = ["Keep matching rows", "Remove matching rows"]


@dataclass
class FilterRowsParams:
    column: str = param("", label="Column", hidden=True)
    op: str = param("=", label="Condition", choices=OPS, hidden=True)
    value: str = param("", label="Value", hidden=True)
    mode: str = param("Keep matching rows", label="Mode", choices=MODES, hidden=True)


FORM = [
    Field("column", "Column", "column"),
    Field("op", "Condition", "choice", choices=OPS),
    Field("value", "Value", "level", depends="column", show_if=lambda p: p.op not in NO_VALUE,
          help="Pick a value of the column, or type one."),
    Field("mode", "Rows to keep", "choice", choices=MODES),
]


def describe(p: FilterRowsParams) -> list[tuple[str, str]]:
    if not p.column:
        return [("rows", "all (choose a condition)")]
    cond = f"{p.column} {p.op}" + ("" if p.op in NO_VALUE else f" {p.value}")
    return [("keep" if p.mode == MODES[0] else "remove", cond)]


def match(df: pd.DataFrame, column: str, op: str, value: str) -> pd.Series:
    """Boolean mask of the rows that satisfy `column op value`."""
    col = df[column]
    if op == "is empty":
        return col.isna() | (as_text(col).str.strip() == "")
    if op == "is not empty":
        return ~(col.isna() | (as_text(col).str.strip() == ""))
    value = str(value).strip()
    if op == "contains":
        return as_text(col).fillna("").str.contains(value, case=False, regex=False)
    nums = pd.to_numeric(col, errors="coerce")
    try:
        v = float(value)
    except ValueError:
        v = None
    numeric = v is not None and pd.api.types.is_numeric_dtype(col)
    if op in ("=", "≠"):
        same = (nums == v) if numeric else (as_text(col).str.strip() == value)
        return same.fillna(False) if op == "=" else ~same.fillna(False)
    if v is None:
        raise ValueError(f"{WHERE}: '{op}' needs a number, got '{value}'.")
    if nums.notna().sum() == 0:
        raise ValueError(f"{WHERE}: column '{column}' has no numbers to compare with '{op}'.")
    cmp = {">": nums > v, "≥": nums >= v, "<": nums < v, "≤": nums <= v}[op]
    return cmp.fillna(False)


@processor(BLOCK_NAME, inputs={"in": TableData}, outputs={"out": TableData}, params=FilterRowsParams,
           window=BLOCK_NAME, describe=describe)
def filter_rows(p: FilterRowsParams, **inputs) -> TableData:
    """Keep or remove the table rows where a column matches a condition (=, ≠, >, <, contains, empty).
    Open the block (Edit…) to choose."""
    t = inputs.get("in")
    if not isinstance(t, TableData):
        get_table(inputs, WHERE)
    if not p.column:
        warn(f"{WHERE}: no condition chosen — all rows pass (Edit… to choose a column)")
        return result(t, t.df.copy(), {"op": BLOCK_NAME, **to_dict(p)})
    if p.op not in OPS:
        raise ValueError(f"{WHERE}: unknown condition '{p.op}'. Use one of: {' '.join(OPS)}")
    check_columns(t.df, [p.column], WHERE)
    mask = match(t.df, p.column, p.op, p.value).to_numpy(bool)
    if p.mode == MODES[1]:
        mask = ~mask
    out = t.df[mask].copy()
    if len(out) == 0:
        warn(f"{WHERE}: no row matches — the output table is empty")
    return result(t, out, {"op": BLOCK_NAME, **to_dict(p), "rows": f"{len(out)} of {t.n_rows}"})
