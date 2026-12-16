"""Group comparisons (Qt-free): what the group-comparison blocks share (Statistics ▸ Two groups, 3+ groups).

Inputs
    The block's grouped input (core/registry.py "in**"): the input side is split into group sections and every
    link plugged into a section is one input of that group. A block gets {group: {port: TableData}}.
    Inputs are compared only when they are the same kind of table: the same id and value columns.

What the user picks (the same in every group-comparison block)
    values      the value column(s) to compare (one test each)
    sample      what one sample (n) is: each input (default) or an id column of the tables (unit, channel …:
                then every unit of every input is a sample)
    split       id columns whose values are tested separately (e.g. band: one test per band)
    Every other id column is averaged within a sample (e.g. the channels of an input when one input = one sample);
    the reduction is said in words ("16 rows averaged into 1 value per input").
    group_names {group: name} (default A, B, C …), pairs {port: pair name} (paired tests; default: the k-th input
    of every group is pair k).

Results
    samples_table(...) gives the table the tests use (one row per sample, per value and split stratum); the blocks
    output it as "samples" so the numbers behind every p can be seen, plotted and exported.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from nims.api import TableData, group_letter, param, parse_group_port, warn

from nims.modlib.internal.statistics.common import (CORRECTION_HELP, CORRECTIONS, HOLM, NO_CORRECTION, P_CORRECTED,
                                                   SIG_CORRECTED, Field, add_correction, correction_field, correction_note,
                                                   d_label, fmt, load_list, short_list, significant, verdict)

EACH_INPUT = ""   # sample = each input
GROUP, INPUT, PAIR = "group", "input", "pair"


# settings stored as JSON text ----------------------------------------------------------------------------
def load_map(text) -> dict:
    """JSON object text -> dict of str -> str ("" -> {})."""
    try:
        v = json.loads(str(text or "") or "{}")
    except ValueError:
        return {}
    return {str(k): str(x) for k, x in v.items()} if isinstance(v, dict) else {}


def dump_map(values: dict) -> str:
    clean = {str(k): str(v) for k, v in (values or {}).items() if str(v).strip()}
    return json.dumps(clean, ensure_ascii=False) if clean else ""


def group_names_of(text) -> dict[int, str]:
    """The block's group names {group number: name} from the stored JSON (for @processor(group_names=…))."""
    out = {}
    for k, v in load_map(text).items():
        if k.isdigit() and v.strip():
            out[int(k)] = v.strip()
    return out


def name_of(group: int, names: dict) -> str:
    return names.get(group) or group_letter(group)


def input_label(port: str, names: dict, base: str = "in") -> str:
    """ "ctrl 2": the name of the input on the block face."""
    g = parse_group_port(base, port)
    return f"{name_of(g[0], names)} {g[1]}" if g else port


# inputs ---------------------------------------------------------------------------------------------------
def gather(grouped, where: str, fewest: int = 2) -> dict[int, dict[str, TableData]]:
    """The connected inputs by group; refuses inputs that are not tables, empty tables, too few groups and
    tables of another kind than the first one."""
    out = {g: dict(ports) for g, ports in (grouped or {}).items() if ports}
    if len(out) < fewest:
        raise ValueError(f"{where}: connect inputs to at least {fewest} groups (each group section on the left of "
                         f"the block takes one or more inputs).")
    first = None
    for g, ports in out.items():
        for port, t in ports.items():
            if not isinstance(t, TableData):
                raise ValueError(f"{where}: input {port} is not a table. Connect result tables (e.g. of Spectral "
                                 f"analysis, Measure, Firing rate).")
            if t.n_rows == 0:
                raise ValueError(f"{where}: the table on input {port} has no rows.")
            kind = (tuple(sorted(id_columns(t))), tuple(sorted(t.value_columns)))
            if first is None:
                first = (port, kind)
            elif kind != first[1]:
                raise ValueError(f"{where}: inputs {first[0]} and {port} are not the same kind of table "
                                 f"(columns {short_list(sorted(set(first[1][0] + first[1][1])), 8)} vs "
                                 f"{short_list(sorted(set(kind[0] + kind[1])), 8)}). Compare results of the same "
                                 f"kind of block.")
    return out


def id_columns(t: TableData) -> list[str]:
    """Columns that say what a row is about: the table's id columns (else its info columns that are text)."""
    return t.ids or [c for c in t.info_columns]


def first_table(grouped) -> TableData | None:
    for ports in (grouped or {}).values():
        for t in ports.values():
            if isinstance(t, TableData):
                return t
    return None


def pair_names(grouped: dict, pairs: dict) -> dict[str, str]:
    """Pair name of every input: the user's ({port: name}) or, by default, its place in its group ("1", "2" …)."""
    out = {}
    for g, ports in grouped.items():
        for k, port in enumerate(sorted(ports, key=lambda p: parse_group_port("in", p) or (0, 0)), 1):
            out[port] = str(pairs.get(port) or k)
    return out


# samples --------------------------------------------------------------------------------------------------
@dataclass
class Samples:
    """One row per sample, per split stratum: group, input, pair, [sample id], split columns, value columns."""
    df: pd.DataFrame
    values: list[str]
    split: list[str]
    sample: str
    averaged: list[str] = field(default_factory=list)   # id columns averaged within a sample
    rows_per_sample: float = 1.0
    names: dict = field(default_factory=dict)
    cols: tuple = (GROUP, INPUT, PAIR)   # the names of the group / input / pair columns (column_names)

    @property
    def key(self) -> list[str]:
        """Columns that say which sample a row is (paired tests match them across groups, without the group)."""
        return [self.cols[2]] + ([self.sample] if self.sample else [])

    def note(self) -> str:
        """ "Each input is one sample (16 rows averaged into 1 per input: channel)"."""
        unit = "input" if not self.sample else self.sample
        text = f"one sample = one {unit}"
        if self.averaged and self.rows_per_sample > 1:
            text += (f" ({self.rows_per_sample:g} rows averaged into 1 per {unit}: "
                     f"{', '.join(self.averaged)})")
        return text

    def strata(self):
        """[(stratum values dict, rows of df)] — one per combination of the split columns (one when none)."""
        if not self.split:
            return [({}, self.df)]
        return [(dict(zip(self.split, k if isinstance(k, tuple) else (k,))), part)
                for k, part in self.df.groupby(self.split, sort=False, dropna=False)]


def column_names(taken) -> tuple[str, str, str]:
    """Names of the group / input / pair columns that are not columns of the inputs already (Coherence tables
    have a "pair" column: the pair of channels)."""
    taken, out = set(taken) | {"_group"}, []
    for base in (GROUP, INPUT, PAIR):
        name, k = base, 0
        while name in taken:
            k += 1
            name = f"input {base}" if k == 1 else f"input {base} {k}"
        taken.add(name)
        out.append(name)
    return tuple(out)


def samples_table(grouped: dict, values: list[str], sample: str, split: list[str], names: dict, pairs: dict,
                  where: str) -> Samples:
    """The samples the tests use (module docstring)."""
    t0 = first_table(grouped)
    ids = id_columns(t0)
    if not values:
        raise ValueError(f"{where}: choose the value(s) to compare in the editor (double-click the block).")
    missing = [v for v in values if v not in t0.value_columns]
    if missing:
        raise ValueError(f"{where}: {short_list(missing)} is not a value column of the inputs. Values: "
                         f"{short_list(t0.value_columns, 10)}.")
    for c in ([sample] if sample else []) + list(split):
        if c not in ids:
            raise ValueError(f"{where}: '{c}' is not a column that says what a row is ({short_list(ids, 10)}).")
    if sample and sample in split:
        raise ValueError(f"{where}: '{sample}' cannot be both the sample and tested separately.")
    keep = list(split) + ([sample] if sample else [])
    averaged = [c for c in ids if c not in keep]
    pair_of = pair_names(grouped, pairs)
    group_col, input_col, pair_col = cols = column_names(list(t0.df.columns))
    parts, counts = [], []
    for g, ports in grouped.items():
        for port, t in ports.items():
            df = t.df
            vals = df[values].apply(pd.to_numeric, errors="coerce")
            frame = pd.concat([df[keep].reset_index(drop=True), vals.reset_index(drop=True)], axis=1)
            if keep:
                agg = frame.groupby(keep, sort=False, dropna=False)
                part = agg[values].mean().reset_index()
                counts += list(agg.size())
            else:
                part = vals.mean().to_frame().T
                counts.append(len(frame))
            part.insert(0, pair_col, pair_of[port])
            part.insert(0, input_col, input_label(port, names))
            part.insert(0, group_col, name_of(g, names))
            part["_group"] = g
            parts.append(part)
    df = pd.concat(parts, ignore_index=True)
    per = float(np.mean(counts)) if counts else 1.0
    return Samples(df=df, values=list(values), split=list(split), sample=sample, averaged=averaged,
                   rows_per_sample=round(per, 2), names=dict(names), cols=cols)


def group_values(part: pd.DataFrame, value: str) -> dict[int, np.ndarray]:
    """Finite values of one value column per group (groups in number order)."""
    out = {}
    for g, rows in part.groupby("_group", sort=True):
        v = pd.to_numeric(rows[value], errors="coerce").to_numpy(float)
        out[int(g)] = v[np.isfinite(v)]
    return out


def paired_values(s: Samples, part: pd.DataFrame, value: str, a: int, b: int, where: str):
    """Aligned values of groups a and b for the same pairs (and the same sample id); left-out ones are warned.
    Returns (xa, xb, [(input in a, input in b)] per pair)."""
    key = s.key
    sa = part[part["_group"] == a].set_index(key)
    sb = part[part["_group"] == b].set_index(key)
    for g, side in ((a, sa), (b, sb)):
        dup = side.index[side.index.duplicated()].unique()
        if len(dup):
            raise ValueError(f"{where}: pair {short_list(map(str, dup))} appears more than once in group "
                             f"{name_of(g, s.names)}. Give every input of a group its own pair (Pairs in the editor).")
    both = sa.index.intersection(sb.index, sort=False)
    lost = len(sa) + len(sb) - 2 * len(both)
    if lost:
        warn(f"{where}: {lost} sample(s) have no partner in the other group and were left out "
             f"(pairs: {short_list(map(str, sa.index.difference(sb.index).append(sb.index.difference(sa.index))))})")
    xa = pd.to_numeric(sa.loc[both, value], errors="coerce").to_numpy(float)
    xb = pd.to_numeric(sb.loc[both, value], errors="coerce").to_numpy(float)
    ok = np.isfinite(xa) & np.isfinite(xb)
    if (~ok).any():
        warn(f"{where}: {int((~ok).sum())} pair(s) with a missing value were left out")
    who = list(zip(sa.loc[both, s.cols[1]], sb.loc[both, s.cols[1]]))
    return xa[ok], xb[ok], [w for w, k in zip(who, ok) if k]


def samples_output(s: Samples, table: TableData, step: dict) -> TableData:
    """The samples as an output table (group, input, pair, [sample], split columns: ids; values). The first two
    id columns are always the group and the input, the first info column the pair."""
    df = s.df.drop(columns=["_group"])
    ids = list(s.cols[:2]) + ([s.sample] if s.sample else []) + list(s.split)
    return TableData.from_columns(df, ids=ids, info=[s.cols[2]], source=dict(table.source),
                                  history=list(table.history) + [step])


# the settings every group-comparison block has ------------------------------------------------------------
@dataclass
class GroupParams:
    """Settings of a group-comparison block (a block's own params class adds its options after these)."""
    values: str = param("", label="Values", hidden=True)
    sample: str = param(EACH_INPUT, label="One sample is", hidden=True)
    split: str = param("", label="Test separately per", hidden=True)
    group_names: str = param("", label="Group names", hidden=True)
    pairs: str = param("", label="Pairs", hidden=True)
    alpha: float = param(0.05, label="Alpha", min=0.0001, max=0.5, hidden=True)
    correction: str = param(HOLM, label="Correct for several tests", choices=CORRECTIONS, hidden=True)


def group_fields(paired: bool = False) -> list[Field]:
    """The form fields of GroupParams (the editor window shows the groups, inputs and pairs itself)."""
    return [
        Field("values", "Values to compare", "columns", role="value",
              help="The measurement(s) to compare between the groups (one test each)."),
        Field("sample", "One sample (n) is", "column", role="id", optional=True, none_label="each input",
              help="What counts as one independent sample. Usually each input (one recording / one animal): the "
                   "rows of an input are averaged into one value. Choose a column (e.g. unit) only when those "
                   "are independent of each other." + (" Pairs are then matched by input pair and this column."
                                                       if paired else "")),
        Field("split", "Test separately per", "columns", role="id",
              help="Columns whose values are tested one by one (e.g. band: one test per band). Rows of other "
                   "columns are averaged."),
        Field("alpha", "Significance level", "number", min=0.0001, max=0.5, decimals=4,
              help="A difference is called significant when p is below this value (usually 0.05)."),
        correction_field(help=CORRECTION_HELP + "\nUsed when there is more than one test (several values, or "
                                                "'Test separately per')."),
    ]


def describe_groups(p) -> list[tuple[str, str]]:
    vals = load_list(p.values)
    return [("values", short_list(vals) if vals else "(choose)"),
            ("n", "each input" if not p.sample else f"each {p.sample}")] + (
        [("per", short_list(load_list(p.split)))] if load_list(p.split) else [])


# two groups ---------------------------------------------------------------------------------------------
def two_group_results(s: Samples, test, where: str, paired: bool, alpha: float, correction: str,
                      stat_name: str, effect_name: str, use_median: bool = False) -> pd.DataFrame:
    """One result row per split stratum and value. `test(xa, xb) -> (statistic, df, p, effect)`; paired: xa / xb
    are aligned pairs."""
    a, b = 1, 2
    na_, nb_ = name_of(a, s.names), name_of(b, s.names)
    rows = []
    for stratum, part in s.strata():
        for value in s.values:
            if paired:
                xa, xb, who = paired_values(s, part, value, a, b, where)
            else:
                v = group_values(part, value)
                xa, xb, who = v.get(a, np.array([])), v.get(b, np.array([])), []
            if len(xa) < 2 or len(xb) < 2:
                raise ValueError(f"{where}: {value}{_in(stratum)}: each group needs at least 2 samples "
                                 f"({na_}: {len(xa)}, {nb_}: {len(xb)}). One sample is {s.note()}.")
            why = ""
            spread = [xb - xa] if paired else [xa, xb]
            scale = max(float(np.max(np.abs(np.r_[xa, xb]))), 1e-300)
            if all(np.ptp(x) <= 1e-9 * scale for x in spread):   # rounding noise only: a test would give any p
                why = "the values within each group do not vary" if not paired else "every pair differs by the same amount"
                stat = dof = p = eff = float("nan")
            else:
                try:
                    with np.errstate(all="ignore"):
                        stat, dof, p, eff = test(xa, xb)
                except ValueError as e:   # this test only; the others still run
                    stat = dof = p = eff = float("nan")
                    why = str(e).split(": ", 1)[-1]
            if not why and not np.isfinite(p):
                why = "the values do not vary"
            center = np.median if use_median else np.mean
            row = {"variable": value, "group A": na_, "group B": nb_}
            if paired:
                d = xb - xa
                row.update({"n pairs": len(xa), "mean A": float(np.mean(xa)), "mean B": float(np.mean(xb)),
                            "mean difference (B − A)": float(np.mean(d)),
                            "SD of differences": float(np.std(d, ddof=1)), "median difference": float(np.median(d))})
            else:
                row.update({"n A": len(xa), "n B": len(xb), "mean A": float(np.mean(xa)), "mean B": float(np.mean(xb)),
                            "SD A": float(np.std(xa, ddof=1)), "SD B": float(np.std(xb, ddof=1)),
                            "median A": float(np.median(xa)), "median B": float(np.median(xb)),
                            "difference (B − A)": float(np.mean(xb) - np.mean(xa))})
            row.update({stat_name: stat, "df": dof, "p": p, effect_name: eff, "effect size": d_label(eff),
                        "significant": "yes" if significant(p, alpha) else "no"})
            row["_centers"] = (float(center(xa)), float(center(xb)), "median" if use_median else "mean")
            row["_pairs"] = who
            row["_why"] = why
            taken = set(row) | {P_CORRECTED, SIG_CORRECTED, "conclusion", "pairs"}
            # the split columns first, renamed when a result column has their name (a split column "p" …)
            rows.append({(k if k not in taken else f"{k} (per)"): v for k, v in stratum.items()} | row)
    df = pd.DataFrame(rows)
    df = add_correction(df, correction if len(df) > 1 else NO_CORRECTION, alpha)
    m = len(df)
    texts, pair_text = [], []
    for _, row in df.iterrows():
        p = row[P_CORRECTED] if P_CORRECTED in df.columns else row["p"]
        ma, mb, word = row["_centers"]
        pair_text.append("; ".join(f"{x}–{y}" for x, y in row["_pairs"]))
        if row["_why"]:
            texts.append(f"could not be computed ({row['_why']}): {row['variable']} — {word} {fmt(ma)} in {na_}, "
                         f"{fmt(mb)} in {nb_}. {s.note().capitalize()}.")
            continue
        head = verdict(p, alpha)
        if P_CORRECTED in df.columns:
            head = f"{correction_note(correction, m)}, " + head
        if significant(p, alpha):
            what = (f"{row['variable']} is {'higher' if mb > ma else 'lower'} in {nb_} ({word} {fmt(mb)}) "
                    f"than in {na_} ({word} {fmt(ma)})")
        else:
            what = (f"no evidence that {row['variable']} differs between {na_} ({word} {fmt(ma)}) and "
                    f"{nb_} ({word} {fmt(mb)})")
        texts.append(f"{head}: {what}; {d_label(row[effect_name])} effect ({effect_name} = "
                     f"{fmt(row[effect_name], 2)}). {s.note().capitalize()}.")
    df["conclusion"] = texts
    if paired:
        df["pairs"] = pair_text
    return df.drop(columns=["_centers", "_pairs", "_why"])


def _in(stratum: dict) -> str:
    return f" ({', '.join(f'{k} {v}' for k, v in stratum.items())})" if stratum else ""


def cohen_d(xa, xb) -> float:
    """Cohen's d of two independent samples (pooled SD)."""
    na, nb = len(xa), len(xb)
    sp = np.sqrt(((na - 1) * np.var(xa, ddof=1) + (nb - 1) * np.var(xb, ddof=1)) / (na + nb - 2))
    return float((np.mean(xb) - np.mean(xa)) / sp) if sp > 0 else float("nan")


def cohen_dz(xa, xb) -> float:
    """Cohen's d_z of paired samples: mean difference / SD of the differences."""
    d = np.asarray(xb) - np.asarray(xa)
    sd = np.std(d, ddof=1)
    return float(np.mean(d) / sd) if sd > 0 else float("nan")


__all__ = ["EACH_INPUT", "GROUP", "INPUT", "PAIR", "GroupParams", "Samples", "cohen_d", "cohen_dz",
           "describe_groups", "dump_map", "first_table", "gather", "group_fields", "group_names_of", "group_values",
           "id_columns", "input_label", "load_map", "name_of", "pair_names", "paired_values", "samples_output",
           "samples_table", "two_group_results"]
