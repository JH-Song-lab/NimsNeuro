"""Block: Descriptive summary — n, mean, SD, SEM, median, min, max of number columns, per group.

Columns are picked in the editor window (double-click the block). The output has one row per group
(combination of the "group by" columns, in order of appearance) and value column:

    group …   variable   n   mean   SD   SEM   median   min   max

Missing values are left out (n counts the values used). SD is the sample SD (n − 1), SEM = SD / √n.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from nims.api import TableData, param, processor, to_dict, warn
from nims.modlib.internal.statistics.common import (Field, check_columns, get_table, load_list, numeric_columns,
                                                    result, short_list)

BLOCK_NAME = "Descriptive summary"
WHERE = BLOCK_NAME
OUT_COLUMNS = ["variable", "n", "mean", "SD", "SEM", "median", "min", "max"]   # result columns after the groups


@dataclass
class SummaryParams:
    values: str = param("", label="Value columns", hidden=True, help="Number columns to summarise (empty = all)")
    group_by: str = param("", label="Group by", hidden=True, help="Columns that define the groups (optional)")


FORM = [
    Field("values", "Values to summarise", "columns", numeric=True,
          help="Number columns to summarise. None ticked = every number column (except the group columns)."),
    Field("group_by", "Group by (optional)", "columns",
          help="One row per combination of these columns, e.g. condition, or condition + animal."),
]


def describe(p: SummaryParams) -> list[tuple[str, str]]:
    vals, groups = load_list(p.values), load_list(p.group_by)
    return [("values", short_list(vals) if vals else "all number columns"),
            ("by", short_list(groups) if groups else "(whole table)")]


def stats_row(v: pd.Series) -> dict:
    v = v.dropna().to_numpy(dtype=float)
    n = len(v)
    sd = float(np.std(v, ddof=1)) if n > 1 else float("nan")
    return {"n": n, "mean": float(np.mean(v)) if n else float("nan"), "SD": sd,
            "SEM": sd / np.sqrt(n) if n > 1 else float("nan"),
            "median": float(np.median(v)) if n else float("nan"),
            "min": float(np.min(v)) if n else float("nan"), "max": float(np.max(v)) if n else float("nan")}


@processor(BLOCK_NAME, inputs={"in": TableData}, outputs={"out": TableData}, params=SummaryParams,
           window=BLOCK_NAME, describe=describe)
def descriptive_summary(p: SummaryParams, **inputs) -> TableData:
    """n, mean, SD, SEM, median, min and max of number columns, optionally per group. Open the block (Edit…)
    to choose columns."""
    t = get_table(inputs, WHERE)
    df = t.df
    groups = load_list(p.group_by)
    values = load_list(p.values)
    check_columns(df, groups + values, WHERE)
    taken = [g for g in groups if g in OUT_COLUMNS]
    if taken:
        raise ValueError(f"{WHERE}: the group column '{taken[0]}' has the name of a result column "
                         f"({', '.join(OUT_COLUMNS)}). Rename it first (Select columns) or group by another column.")
    if not values:
        values = [c for c in numeric_columns(df) if c not in groups]
        if not values:
            raise ValueError(f"{WHERE}: the table has no number columns to summarise.")
    data = df[groups + [c for c in values if c not in groups]].copy()
    for c in values:
        data[c] = pd.to_numeric(df[c], errors="coerce")
        if data[c].notna().sum() == 0:
            warn(f"{WHERE}: column '{c}' has no numbers")
    rows = []
    if groups:
        for key, part in data.groupby(groups, sort=False, dropna=False):
            key = key if isinstance(key, tuple) else (key,)
            for c in values:
                rows.append({**dict(zip(groups, key)), "variable": c, **stats_row(part[c])})
    else:
        rows = [{"variable": c, **stats_row(data[c])} for c in values]
    out = pd.DataFrame(rows, columns=groups + OUT_COLUMNS)
    return result(t, out, {"op": BLOCK_NAME, **to_dict(p)}, ids=groups + ["variable"])
