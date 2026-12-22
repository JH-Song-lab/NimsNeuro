"""Block: Describe — n, mean, SD, SEM, median and range of the values of result tables.

Inputs: plug one or more result tables of the same kind; every link is one input (one recording).

Pick in the editor window (double-click the block): the values (none ticked = all), what one sample (n) is — each input
by default: its rows (channels, units …) are averaged; or a column such as unit, or each row — and columns to describe
separately (e.g. band).

Outputs: "out" — one row per value (and split value): n, mean, SD (n − 1), SEM = SD / √n, the 95 % confidence interval of
the mean (t), median, Q1 and Q3 (the middle half lies between them), min, max. "samples" — the values described, one
row per sample. Missing values are left out.
To compare groups use the blocks of Two groups and 3+ groups: they show the same numbers for every group.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from nims.api import TableData, param, processor, warn
from nims.modlib.internal.statistics.common import Field, load_list, short_list
from nims.modlib.internal.statistics.groups import (EACH_INPUT, EACH_ROW, gather, samples_output, samples_table,
                                                    split_names)

BLOCK_NAME = "Describe"
WHERE = BLOCK_NAME
COLUMNS = ["variable", "n", "mean", "SD", "SEM", "95% CI low", "95% CI high", "median", "Q1", "Q3", "min", "max"]


@dataclass
class DescribeParams:
    values: str = param("", label="Values", hidden=True)
    sample: str = param(EACH_INPUT, label="One sample is", hidden=True)
    split: str = param("", label="Separately per", hidden=True)


FORM = [
    Field("values", "Values to describe", "columns", role="value", help="None ticked = all values."),
    Field("sample", "One sample (n) is", "column", role="sample", optional=True, none_label="each input",
          help="Each input: one recording or animal, its rows averaged into one value. A column (e.g. unit): every unit "
               "of every input. Each row: every row of the tables."),
    Field("split", "Separately per", "columns", role="id",
          help="One result row for every value of these columns (e.g. band). Rows of other columns are averaged."),
]


def _describe(p: DescribeParams):
    values, split = load_list(p.values), load_list(p.split)
    return [("values", short_list(values) if values else "all"),
            ("n", "each input" if not p.sample else p.sample if p.sample == EACH_ROW else f"each {p.sample}")] + (
        [("per", short_list(split))] if split else [])


def numbers_of(v) -> dict:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    n, nan = len(v), float("nan")
    if n == 0:
        return dict(zip(COLUMNS[1:], [0] + [nan] * 10))
    mean, sd = float(np.mean(v)), float(np.std(v, ddof=1)) if n > 1 else nan
    sem = sd / np.sqrt(n)
    half = float(stats.t.ppf(0.975, n - 1)) * sem if n > 1 else nan
    q1, median, q3 = (float(q) for q in np.percentile(v, [25, 50, 75]))
    return dict(zip(COLUMNS[1:], [n, mean, sd, float(sem), mean - half, mean + half, median, q1, q3, float(v.min()),
                                  float(v.max())]))


@processor(BLOCK_NAME, inputs={"in*": TableData}, outputs={"out": TableData, "samples": TableData}, params=DescribeParams,
           window=BLOCK_NAME, describe=_describe)
def describe(p: DescribeParams, **inputs) -> dict:
    """n, mean, SD, SEM, confidence interval, median and range of the values of result tables. Plug one table per
    recording. Open the block (Edit…) to choose."""
    ports = {f"in{k}": t for k, t in enumerate(inputs.get("in") or [], 1)}
    if not ports:
        raise ValueError(f"{WHERE}: connect at least one result table.")
    gather({1: ports}, WHERE, fewest=1)
    t0 = ports["in1"]
    values = load_list(p.values) or list(t0.value_columns)
    s = samples_table({1: ports}, values, p.sample, load_list(p.split), {}, {}, WHERE)
    rows = [split_names(stratum, COLUMNS) | {"variable": v} | numbers_of(part[v]) for stratum, part in s.strata()
            for v in values]
    out = pd.DataFrame(rows)
    if out["n"].max() < 2:
        warn(f"{WHERE}: only 1 sample ({s.note()}). Connect more inputs, or choose another 'One sample (n) is' in the "
             f"editor.")
    step = {"op": WHERE, "values": values, "sample": p.sample or "each input"}
    table = TableData.from_columns(out, ids=list(out.columns[:len(s.split)]) + ["variable"], source=dict(t0.source),
                                   history=list(t0.history) + [step])
    return {"out": table, "samples": samples_output(s, t0, step)}
