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
from math import comb

import numpy as np
import pandas as pd
from scipy import stats

from nims.api import TableData, group_letter, param, parse_group_port, warn

from nims.modlib.internal.statistics.common import (BONFERRONI, CORRECTION_HELP, CORRECTIONS, HOLM, NO_CORRECTION,
                                                   P_CORRECTED, SIG_CORRECTED, Field, add_correction,
                                                   correction_field, correction_note, d_label, fmt, load_list,
                                                   rank_r_label, sentence, short_list, significant, verdict)

EACH_INPUT = ""   # sample = each input
EACH_ROW = "each row"   # sample = every row of the tables (Relation and Describe)
GROUP, INPUT, PAIR = "group", "input", "pair"
ROW = "row number"   # the sample column when every row is a sample
# id columns that repeat the same measurement: averaging over them is the usual thing to do. Averaging over any
# other column (band, label, time bin …) mixes different things, and the editor window says so.
REPEATS = {"channel", "unit", "epoch", "event", "burst", "window_start_s"}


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
        """ "one sample = one input (16 rows averaged into 1 per input: channel)"."""
        unit = "input" if not self.sample else self.sample
        text = f"one sample = one {unit}" if self.sample != ROW else "one sample = one row"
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
    each_row = sample == EACH_ROW
    if each_row:
        sample = ROW
    for c in ([sample] if sample and not each_row else []) + list(split):
        if c not in ids:
            raise ValueError(f"{where}: '{c}' is not a column that says what a row is ({short_list(ids, 10)}).")
    if sample and sample in split:
        raise ValueError(f"{where}: '{sample}' cannot be both the sample and tested separately.")
    keep = list(split) + ([sample] if sample else [])
    averaged = [] if each_row else [c for c in ids if c not in keep and any(
        varies(t.df, c, keep) for ports in grouped.values() for t in ports.values())]
    called = [name_of(g, names) for g in grouped]
    same = [n for n in dict.fromkeys(called) if called.count(n) > 1]
    if same:
        raise ValueError(f"{where}: more than one group is called '{same[0]}'. Give every group its own name.")
    pair_of = pair_names(grouped, pairs)
    group_col, input_col, pair_col = cols = column_names(list(t0.df.columns))
    parts, counts = [], []
    for g, ports in grouped.items():
        for port, t in ports.items():
            df = t.df if not each_row else t.df.assign(**{ROW: np.arange(1, t.n_rows + 1)})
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


def varies(df: pd.DataFrame, column: str, keep: list[str]) -> bool:
    """Has `column` several values inside one sample (rows with the same `keep` columns)? A sweep's "run" does not when
    its parameters are kept: it only numbers them."""
    if not keep:
        return df[column].nunique() > 1
    return bool((df.groupby(keep, sort=False, dropna=False)[column].nunique() > 1).any())


def averaged_over(t: TableData, sample: str, split: list[str]) -> list[tuple[str, list[str]]]:
    """[(id column, its values)] that are averaged into one sample with these settings (columns with one value
    per sample are left out)."""
    out = []
    keep = [c for c in dict.fromkeys([*split, sample]) if c in t.df.columns]
    for c in id_columns(t) if sample != EACH_ROW else ():
        if c != sample and c not in split:
            values = list(dict.fromkeys(str(v) for v in t.df[c].dropna()))
            if varies(t.df, c, keep):
                out.append((c, values))
    return out


def group_values(part: pd.DataFrame, value: str) -> dict[int, np.ndarray]:
    """Finite values of one value column per group (groups in number order)."""
    out = {}
    for g, rows in part.groupby("_group", sort=True):
        v = pd.to_numeric(rows[value], errors="coerce").to_numpy(float)
        out[int(g)] = v[np.isfinite(v)]
    return out


def matched_values(s: Samples, part: pd.DataFrame, value: str, groups: list[int], where: str):
    """Values of the same pairs (and the same sample id) in every group: (array pairs × groups, [the inputs of each
    pair]). Pairs that miss a group or a value are left out, with a warning."""
    sides = [part[part["_group"] == g].set_index(s.key) for g in groups]
    for g, side in zip(groups, sides):
        dup = side.index[side.index.duplicated()].unique()
        if len(dup):
            raise ValueError(f"{where}: pair {short_list(map(str, dup))} appears more than once in group "
                             f"{name_of(g, s.names)}. Give every input of a group its own pair (Pairs in the editor).")
    every = sides[0].index
    for side in sides[1:]:
        every = every.intersection(side.index, sort=False)
    alone = list(dict.fromkeys(str(k) for side in sides for k in side.index.difference(every, sort=False)))
    if alone:
        lost = sum(len(side) for side in sides) - len(sides) * len(every)
        other = "the other group" if len(groups) == 2 else "every group"
        warn(f"{where}: {lost} sample(s) have no partner in {other} and were left out (pairs: {short_list(alone)})")
    x = np.column_stack([pd.to_numeric(side.loc[every, value], errors="coerce").to_numpy(float) for side in sides])
    ok = np.isfinite(x).all(axis=1)
    if (~ok).any():
        warn(f"{where}: {int((~ok).sum())} pair(s) with a missing value were left out")
    who = list(zip(*(side.loc[every, s.cols[1]] for side in sides)))
    return x[ok], [w for w, k in zip(who, ok) if k]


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
def two_group_block(p, grouped_in, where: str, test, **results) -> dict:
    """What every Two groups block does with its settings `p` (GroupParams) and its grouped input: the samples, one
    test per value and split stratum (two_group_results, which takes `results`), the "out" and "samples" tables."""
    grouped = gather(grouped_in, where)
    values = load_list(p.values)
    s = samples_table(grouped, values, p.sample, load_list(p.split), group_names_of(p.group_names),
                      load_map(p.pairs), where)
    df = two_group_results(s, test, where, alpha=p.alpha, correction=p.correction, **results)
    step = {"op": where, "values": values, "sample": p.sample or "each input"}
    t0 = first_table(grouped)
    out = TableData.from_columns(df, ids=list(s.split) + ["variable"], source=dict(t0.source),
                                 history=list(t0.history) + [step])
    return {"out": out, "samples": samples_output(s, t0, step)}


def two_group_results(s: Samples, test, where: str, paired: bool, alpha: float, correction: str,
                      stat_name: str, effect_name: str, ranks: bool = False, smallest_p=None) -> pd.DataFrame:
    """One result row per split stratum and value. `test(xa, xb) -> (statistic, df, p, effect)`; paired: xa / xb
    are aligned pairs. The sign of the effect says which group is higher (+ = B).
    ranks: a rank test — medians instead of means, no df, the effect is a rank-biserial correlation.
    smallest_p(xa, xb): the smallest p this many samples can give; a warning says when that is not significant."""
    a, b = 1, 2
    label = rank_r_label if ranks else d_label
    na_, nb_ = name_of(a, s.names), name_of(b, s.names)
    rows = []
    for stratum, part in s.strata():
        for value in s.values:
            if paired:
                x, who = matched_values(s, part, value, [a, b], where)
                xa, xb = x.T
            else:
                v = group_values(part, value)
                xa, xb, who = v.get(a, np.array([])), v.get(b, np.array([])), []
            if len(xa) < 2 or len(xb) < 2:
                raise ValueError(f"{where}: {value}{in_text(stratum)}: each group needs at least 2 samples "
                                 f"({na_}: {len(xa)}, {nb_}: {len(xb)}). One sample is {s.note()}.")
            why = ""
            if ranks:   # constant groups that differ can be ranked; only when nothing differs there is no test
                spread = [np.r_[xb - xa, 0.0]] if paired else [np.r_[xa, xb]]
            else:
                spread = [xb - xa] if paired else [xa, xb]
            scale = max(float(np.max(np.abs(np.r_[xa, xb]))), 1e-300)
            if all(np.ptp(x) <= 1e-9 * scale for x in spread):   # rounding noise only: a test would give any p
                why = (("every pair has the same value in both groups" if paired else "all values are the same")
                       if ranks else
                       "every pair differs by the same amount" if paired else "the values within each group do not vary")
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
            center = np.median if ranks else np.mean
            row = {"variable": value, "group A": na_, "group B": nb_}
            if ranks:
                row.update({"n pairs": len(xa)} if paired else {"n A": len(xa), "n B": len(xb)})
                row.update({"median A": float(np.median(xa)), "median B": float(np.median(xb)),
                            "mean A": float(np.mean(xa)), "mean B": float(np.mean(xb))})
                if paired:
                    row["median of differences (B − A)"] = float(np.median(xb - xa))
                else:
                    row["difference of medians (B − A)"] = float(np.median(xb) - np.median(xa))
            elif paired:
                d = xb - xa
                row.update({"n pairs": len(xa), "mean A": float(np.mean(xa)), "mean B": float(np.mean(xb)),
                            "mean difference (B − A)": float(np.mean(d)),
                            "SD of differences": float(np.std(d, ddof=1)), "median difference": float(np.median(d))})
            else:
                row.update({"n A": len(xa), "n B": len(xb), "mean A": float(np.mean(xa)), "mean B": float(np.mean(xb)),
                            "SD A": float(np.std(xa, ddof=1)), "SD B": float(np.std(xb, ddof=1)),
                            "median A": float(np.median(xa)), "median B": float(np.median(xb)),
                            "difference (B − A)": float(np.mean(xb) - np.mean(xa))})
            row.update({stat_name: stat} | ({} if ranks else {"df": dof})
                       | {"p": p, effect_name: eff, "effect size": label(eff),
                          "significant": "yes" if significant(p, alpha) else "no"})
            row["_floor"] = smallest_p(xa, xb) if smallest_p is not None and np.isfinite(p) else float("nan")
            row["_centers"] = (float(center(xa)), float(center(xb)), "median" if ranks else "mean")
            row["_pairs"] = who
            row["_why"] = why
            taken = set(row) | {P_CORRECTED, SIG_CORRECTED, "conclusion", "pairs"}
            rows.append(split_names(stratum, taken) | row)   # the split columns first
    df = pd.DataFrame(rows)
    df = add_correction(df, correction if len(df) > 1 else NO_CORRECTION, alpha)
    m = len(df)
    warn_too_few(df, where, alpha, correction)
    texts, pair_text = [], []
    for _, row in df.iterrows():
        p = row[P_CORRECTED] if P_CORRECTED in df.columns else row["p"]
        ma, mb, word = row["_centers"]
        pair_text.append("; ".join(f"{x}–{y}" for x, y in row["_pairs"]))
        if row["_why"]:
            texts.append(f"could not be computed ({row['_why']}): {row['variable']} — {word} {fmt(ma)} in {na_}, "
                         f"{fmt(mb)} in {nb_}. {sentence(s.note())}.")
            continue
        head = verdict(p, alpha)
        if P_CORRECTED in df.columns:
            head = f"{correction_note(correction, m)}, " + head
        if significant(p, alpha):
            verb = "tends to be" if ranks else "is"   # ranks: the medians can be equal, or the other way round
            what = (f"{row['variable']} {verb} {'higher' if row[effect_name] > 0 else 'lower'} in {nb_} "
                    f"({word} {fmt(mb)}) "
                    f"than in {na_} ({word} {fmt(ma)})")
        else:
            what = (f"no evidence that {row['variable']} differs between {na_} ({word} {fmt(ma)}) and "
                    f"{nb_} ({word} {fmt(mb)})")
        texts.append(f"{head}: {what}; {label(row[effect_name])} effect ({effect_name} = "
                     f"{fmt(row[effect_name], 2)}). {sentence(s.note())}.")
    df["conclusion"] = texts
    if paired:
        df["pairs"] = pair_text
    return df.drop(columns=["_centers", "_pairs", "_why", "_floor"])


def warn_too_few(df: pd.DataFrame, where: str, alpha: float, correction: str):
    """Warn when so few samples can never give a significant p, however large the difference ("_floor": the
    smallest p a row can have). Bonferroni and Holm multiply the smallest p by the number of tests."""
    floors = df["_floor"].dropna()
    if floors.empty:
        return
    tests = int(np.isfinite(df["p"]).sum()) if correction in (BONFERRONI, HOLM) else 1
    if floors.min() * tests >= alpha:
        times = f" (× {tests} tests = {fmt(min(1.0, floors.min() * tests), 2)} after correction)" if tests > 1 else ""
        warn(f"{where}: too few samples — p cannot be smaller than {fmt(floors.min(), 2)}{times}, so nothing can be "
             f"significant at {alpha:g}, however large the difference. Add samples"
             + (", or make fewer tests at once." if tests > 1 else "."))
    elif (floors >= alpha).any():
        warn(f"{where}: too few samples in {int((floors >= alpha).sum())} of {len(df)} tests — their p cannot be "
             f"smaller than {fmt(floors.max(), 2)}, so they cannot be significant at {alpha:g}.")


def split_names(stratum: dict, taken) -> dict:
    """The split columns of a result row, renamed when a result column has their name (a split column "p" …)."""
    return {(k if k not in taken else f"{k} (per)"): v for k, v in stratum.items()}


def in_text(stratum: dict) -> str:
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


# rank tests -----------------------------------------------------------------------------------------------
EXACT_UP_TO = 50_000   # ways to split the samples into the two groups that are all counted when there are ties


def mann_whitney(xa, xb) -> tuple[float, float, float, float]:
    """(U of B, nan, two-sided p, rank-biserial r) of two independent samples. U = pairs (a, b) with b larger, ties
    count half; r = 2U / (nA·nB) − 1: +1 = every b above every a. With ties the usual p is a normal approximation,
    far too small for a few samples (3 vs 3: 0.047 instead of 0.1), so then every split is counted (exact)."""
    na, nb = len(xa), len(xb)
    ties = len(np.unique(np.r_[xa, xb])) < na + nb
    method = "auto"
    if ties and comb(na + nb, na) <= EXACT_UP_TO:
        method = stats.PermutationMethod(n_resamples=EXACT_UP_TO, batch=5000)
    r = stats.mannwhitneyu(xb, xa, alternative="two-sided", method=method)
    return float(r.statistic), float("nan"), float(r.pvalue), float(2 * r.statistic / (na * nb) - 1)


def mann_whitney_smallest_p(xa, xb) -> float:
    """Every b above every a: 2 of all the ways to split the samples."""
    return min(1.0, 2 / comb(len(xa) + len(xb), len(xa)))


def wilcoxon_signed(xa, xb) -> tuple[float, float, float, float]:
    """(W, nan, two-sided p, rank-biserial r) of paired samples. Pairs without a change are left out (Wilcoxon's
    way); W = the smaller of the rank sums of the rises and the falls; r = (rises − falls) / all ranks: +1 = every
    pair rises."""
    d = _changes(xa, xb)
    ranks = stats.rankdata(np.abs(d))
    r = stats.wilcoxon(d, alternative="two-sided")
    return float(r.statistic), float("nan"), float(r.pvalue), float(np.sum(ranks * np.sign(d)) / np.sum(ranks))


def wilcoxon_smallest_p(xa, xb) -> float:
    """Every pair changes in the same direction: 2 of the 2ⁿ ways to give the n changes a sign."""
    return min(1.0, 2.0 ** (1 - len(_changes(xa, xb))))


def _changes(xa, xb) -> np.ndarray:
    d = np.asarray(xb, float) - np.asarray(xa, float)
    return d[d != 0]


__all__ = ["EACH_INPUT", "EACH_ROW", "GROUP", "INPUT", "PAIR", "REPEATS", "GroupParams", "Samples", "averaged_over", "cohen_d",
           "cohen_dz", "describe_groups", "dump_map", "first_table", "gather", "group_fields", "group_names_of",
           "group_values", "id_columns", "in_text", "input_label", "load_map", "mann_whitney",
           "mann_whitney_smallest_p", "matched_values", "name_of", "pair_names", "samples_output", "samples_table",
           "split_names", "two_group_block", "two_group_results", "warn_too_few", "wilcoxon_signed",
           "wilcoxon_smallest_p"]
