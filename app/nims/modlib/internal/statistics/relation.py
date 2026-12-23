"""Relation between two values over the same samples (Qt-free): what Statistics ▸ Relation shares.

Inputs: "x" wires, and "y" wires when the second value comes from another block (the k-th x and the k-th y belong
together: e.g. the band power and the firing rate of the same recording). Without y wires both values come from the
x tables. Rows become samples as in the group comparisons (groups.py): one per input, per value of an id column, or
one per row; a column to test separately per may be in one of the two tables only (e.g. band: every band's power
against the same firing rate).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations

import numpy as np
import pandas as pd
from scipy import stats

from nims.api import TableData, param, warn

from nims.modlib.internal.statistics.common import (HOLM, NO_CORRECTION, P_CORRECTED, SIG_CORRECTED, CORRECTIONS, Field,
                                                    add_correction, correction_field, correction_note, fmt, load_list,
                                                    r_label, sentence, short_list, significant, verdict)
from nims.modlib.internal.statistics.groups import (EACH_INPUT, EACH_ROW, gather, id_columns, in_text, samples_table,
                                                    split_names, warn_too_few)

EXACT_UP_TO = 9     # samples: Spearman's p counts every order of the ranks (9! = 362 880), more = t approximation


@dataclass
class RelationParams:
    x_values: str = param("", label="X", hidden=True)
    y_values: str = param("", label="Y", hidden=True)
    sample: str = param(EACH_INPUT, label="One sample is", hidden=True)
    split: str = param("", label="Test separately per", hidden=True)
    alpha: float = param(0.05, label="Alpha", min=0.0001, max=0.5, hidden=True)
    correction: str = param(HOLM, label="Correct for several tests", choices=CORRECTIONS, hidden=True)


def relation_fields() -> list[Field]:
    return [
        Field("x_values", "X", "columns", role="x", help="Value(s) of the x inputs."),
        Field("y_values", "Y", "columns", role="y",
              help="Value(s) of the y inputs, or of the x inputs when nothing is plugged into y. Every X is tested "
                   "against every Y."),
        Field("sample", "One sample (n) is", "column", role="sample", optional=True, none_label="each input",
              help="What one point is. Each input: one recording or animal, its rows averaged. A column (e.g. unit): "
                   "one point per unit of every input; use it only when those are independent of each other. Each "
                   "row: every row of the table is a point."),
        Field("split", "Test separately per", "columns", role="id",
              help="Columns whose values are tested one by one (e.g. band: one test per band). Rows of other columns "
                   "are averaged."),
        Field("alpha", "Significance level", "number", min=0.0001, max=0.5, decimals=4,
              help="A relation is called significant when p is below this value (usually 0.05)."),
        correction_field(),
    ]


def describe_relation(p: RelationParams) -> list[tuple[str, str]]:
    x, y, split = load_list(p.x_values), load_list(p.y_values), load_list(p.split)
    return [("x / y", f"{short_list(x, 2) or '?'} / {short_list(y, 2) or '?'}"),
            ("n", {EACH_INPUT: "each input"}.get(p.sample) or (p.sample if p.sample == EACH_ROW else f"each {p.sample}"))
            ] + ([("per", short_list(split))] if split else [])


def relation_block(p: RelationParams, x_in, y_in, where: str, test) -> dict:
    """{"out", "samples"} of a relation block. test(x, y) -> (columns of the result, the coefficient first; p;
    smallest possible p)."""
    x_ports = {f"x{k}": t for k, t in enumerate(x_in or [], 1)}
    y_ports = {f"y{k}": t for k, t in enumerate(y_in or [], 1)}
    if not x_ports:
        raise ValueError(f"{where}: connect result tables to x (and to y when the second value comes from another block).")
    if y_ports and len(y_ports) != len(x_ports):
        raise ValueError(f"{where}: {len(x_ports)} input(s) in x but {len(y_ports)} in y. The first x belongs to the first "
                         f"y, and so on: plug as many into both.")
    gather({1: x_ports}, where, fewest=1)
    if y_ports:
        gather({1: y_ports}, where, fewest=1)
    xs, ys, split = load_list(p.x_values), load_list(p.y_values), load_list(p.split)
    if not xs or not ys:
        raise ValueError(f"{where}: choose the value(s) for {'X' if not xs else 'Y'} in the editor (double-click the block).")
    df, x_names, y_names, keys, note = _points(p, x_ports, y_ports, xs, ys, split, where)
    pairs = [(a, b) for a in x_names for b in y_names if a != b]
    if not pairs:
        raise ValueError(f"{where}: X and Y are the same value. Choose two different ones.")
    results = _results(df, pairs, split, where, test, p.alpha, p.correction, note)
    t0 = next(iter(x_ports.values()))
    step = {"op": where, "x": xs, "y": ys, "sample": p.sample or "each input"}

    def table(d, ids):
        return TableData.from_columns(d, ids=ids, source=dict(t0.source), history=list(t0.history) + [step])

    return {"out": table(results, list(results.columns[:len(split)]) + ["x", "y"]),
            "samples": table(df, keys + split)}


def _points(p, x_ports: dict, y_ports: dict, xs: list[str], ys: list[str], split: list[str], where: str):
    """(one row per point, the X columns, the Y columns, the columns naming a point, "one sample = …")."""
    if not y_ports:
        s = samples_table({1: x_ports}, list(dict.fromkeys(xs + ys)), p.sample, split, {}, {}, where)
        keys = [s.cols[1]] + ([s.sample] if s.sample else [])
        return s.df[keys + split + s.values], xs, ys, keys, s.note()
    if p.sample == EACH_ROW:
        raise ValueError(f"{where}: 'each row' needs both values in the same table (nothing plugged into y). Choose each "
                         f"input or a column that both tables have.")
    ids = [id_columns(next(iter(ports.values()))) for ports in (x_ports, y_ports)]
    unknown = [c for c in split if c not in ids[0] + ids[1]]
    if unknown:
        raise ValueError(f"{where}: '{unknown[0]}' is not a column that says what a row is "
                         f"({short_list(dict.fromkeys(ids[0] + ids[1]), 10)}).")
    sx, sy = (samples_table({1: ports}, vals, p.sample, [c for c in split if c in have], {}, {}, where)
              for ports, vals, have in zip((x_ports, y_ports), (xs, ys), ids))
    both = set(xs) & set(ys)
    x_names = [f"{c} (x)" if c in both else c for c in xs]
    y_names = [f"{c} (y)" if c in both else c for c in ys]
    left = sx.df.drop(columns=["_group", sx.cols[0], sx.cols[1]]).rename(columns={sx.cols[2]: "sample", **dict(zip(xs, x_names))})
    right = sy.df.drop(columns=["_group", *sy.cols[:2]]).rename(columns={sy.cols[2]: "sample", **dict(zip(ys, y_names))})
    keys = ["sample"] + ([p.sample] if p.sample else [])
    on = keys + [c for c in split if c in ids[0] and c in ids[1]]
    df = left.merge(right, on=on, how="inner", sort=False)
    alone = sum(len(a) - len(a.merge(b[on].drop_duplicates(), on=on)) for a, b in ((left, right), (right, left)))
    if alone:
        warn(f"{where}: {alone} sample(s) are only in x or only in y and were left out")
    return df[keys + split + x_names + y_names], x_names, y_names, keys, sx.note()


def _results(df: pd.DataFrame, pairs, split: list[str], where: str, test, alpha: float, correction: str,
             note: str) -> pd.DataFrame:
    parts = [({}, df)] if not split else [(dict(zip(split, k if isinstance(k, tuple) else (k,))), part)
                                          for k, part in df.groupby(split, sort=False, dropna=False)]
    rows = []
    for stratum, part in parts:
        for a, b in pairs:
            v = part[[a, b]].to_numpy(float)
            v = v[np.isfinite(v).all(axis=1)]
            if len(v) < 3:
                raise ValueError(f"{where}: {b} against {a}{in_text(stratum)}: at least 3 samples with both values are "
                                 f"needed (there are {len(v)}); {note}. Connect more inputs, or choose another 'One "
                                 f"sample (n) is' in the editor.")
            x, y = v.T
            why = next((f"{n} does not vary" for n, c in ((a, x), (b, y))
                        if np.ptp(c) <= 1e-9 * max(float(np.max(np.abs(c))), 1e-300)), "")
            columns, p, floor = ({}, float("nan"), float("nan")) if why else test(x, y)
            rows.append((stratum, {"x": a, "y": b, "n": len(v)} | columns
                         | {"p": p, "significant": "yes" if significant(p, alpha) else "no", "_floor": floor, "_why": why}))
    order = max((list(row) for _, row in rows), key=len)
    taken = set(order) | {P_CORRECTED, SIG_CORRECTED, "conclusion", "strength"}
    out = pd.DataFrame([split_names(stratum, taken) | row for stratum, row in rows])
    out = out[[c for c in out.columns if c not in order] + order]
    coefficient = order[3] if len(order) > 7 else None      # x, y, n, then the coefficient
    out.insert(list(out.columns).index("significant"), "strength",
               [r_label(r) for r in out[coefficient]] if coefficient else "n/a")
    out = add_correction(out, correction if len(out) > 1 else NO_CORRECTION, alpha)
    warn_too_few(out, where, alpha, correction)
    texts = []
    for _, row in out.iterrows():
        if row["_why"]:
            texts.append(f"could not be computed ({row['_why']}). {sentence(note)}.")
            continue
        p, r = row[P_CORRECTED] if P_CORRECTED in out.columns else row["p"], row[coefficient]
        head = (f"{correction_note(correction, len(out))}, " if P_CORRECTED in out.columns else "") + verdict(p, alpha)
        what = (f"when {row['x']} is higher, {row['y']} tends to be {'higher' if r > 0 else 'lower'}" if significant(p, alpha)
                else f"no evidence that {row['y']} goes with {row['x']}")
        texts.append(f"{head}: {what}; {row['strength']} relation ({coefficient} = {fmt(r, 2)}). {sentence(note)}.")
    out["conclusion"] = texts
    return out.drop(columns=["_floor", "_why"])


# the coefficients -------------------------------------------------------------------------------------------
def pearson(x, y):
    """Pearson's r with its 95 % confidence interval (Fisher's z; needs 4 samples) and the least-squares line."""
    r = stats.pearsonr(x, y)
    ci = r.confidence_interval(0.95) if len(x) > 3 else (float("nan"), float("nan"))
    slope, intercept = np.polyfit(x, y, 1)
    return ({"r": float(r.statistic), "95% CI low": float(ci[0]), "95% CI high": float(ci[1]), "slope": float(slope),
             "intercept": float(intercept)}, float(r.pvalue), float("nan"))


@lru_cache(maxsize=2)
def _orders(n: int) -> np.ndarray:
    return np.array(list(permutations(range(n))), dtype=np.int8)


def spearman(x, y):
    """Spearman's rho; with few samples p is the share of all orders of the ranks at least as far from no relation."""
    rho, p = (float(v) for v in stats.spearmanr(x, y))
    n, floor = len(x), float("nan")
    if n <= EXACT_UP_TO:
        a, b = (np.rint(2 * stats.rankdata(v)).astype(np.int64) for v in (x, y))
        away = np.abs(n * (b[_orders(n)] @ a) - a.sum() * b.sum())     # whole numbers: |n Σab − Σa Σb|
        p = float(np.mean(away >= abs(n * int(a @ b) - int(a.sum() * b.sum()))))
        floor = float(np.mean(away == away.max()))
    return {"rho": rho, "p method": "exact" if n <= EXACT_UP_TO else "t approximation"}, p, floor


__all__ = ["RelationParams", "describe_relation", "pearson", "relation_block", "relation_fields", "spearman"]
