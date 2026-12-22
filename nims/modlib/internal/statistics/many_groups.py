"""Comparisons of three or more groups (Qt-free): what the blocks of Statistics ▸ 3+ groups share.

many_group_block() does a whole block: the samples (groups.py), one overall test per value and split stratum ("is any
group different?") and, after each, every pair of groups ("which ones?", the post-hoc test). A block gives the two
calculations:

    overall(xs) -> Overall                        xs: one array per group; matched groups: arrays of the same subjects
    pairwise(xs) -> [(i, j, difference, p)]       every pair i < j; p already corrected for the number of pairs;
                                                  the sign of `difference` says which one is higher (+ = j)

Matched groups (the same subjects in every group) use only the subjects that have a value in every group.

Small samples: the usual p of Kruskal-Wallis and Friedman is a chi-square approximation that is wrong for a few
samples. While the possible arrangements of the ranks can be counted (MAX_STATES), p is the exact share of
arrangements at least as extreme; the result says which one it is ("p method").
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, permutations

import numpy as np
import pandas as pd
from scipy import stats

from nims.api import TableData

from nims.modlib.internal.statistics.common import (HOLM, NO_CORRECTION, P_CORRECTED, SIG_CORRECTED, add_correction,
                                                    adjust_p, correction_note, fmt, load_list, p_text,
                                                    significant, verdict)
from nims.modlib.internal.statistics.groups import (Samples, first_table, gather, group_names_of, group_values, in_text,
                                                    load_map, matched_values, name_of, samples_output, samples_table,
                                                    split_names, warn_too_few)

EXACT, CHI2 = "exact", "chi-square"
MAX_STATES = 1_000_000        # rank arrangements (merged when equal) kept while counting; more = chi-square
OVERALL_NS = "overall test not significant: interpret with care"


@dataclass
class Overall:
    """Result of an overall test. columns: the test's own result columns, the statistic first."""
    columns: dict
    p: float
    effect: float
    smallest_p: float = float("nan")    # the smallest p this many samples can give (exact tests)


def share_label(v: float) -> str:
    """Size of a share of the variance (eta², partial eta², epsilon²) in words (Cohen 1988: 0.01 / 0.06 / 0.14)."""
    if v is None or not np.isfinite(v):
        return "n/a"
    return "negligible" if v < 0.01 else "small" if v < 0.06 else "medium" if v < 0.14 else "large"


def agreement_label(w: float) -> str:
    """Size of Kendall's W in words (0.1 / 0.3 / 0.5)."""
    if w is None or not np.isfinite(w):
        return "n/a"
    return "negligible" if w < 0.1 else "small" if w < 0.3 else "medium" if w < 0.5 else "large"


# the block -------------------------------------------------------------------------------------------------
def many_group_block(p, grouped_in, where: str, overall, pairwise, *, paired: bool, ranks: bool, effect_name: str,
                     posthoc_name: str, two_groups: str, size=share_label, constant=None) -> dict:
    """{"out", "posthoc", "samples"} of a block with settings `p` (GroupParams). two_groups: the block to use for two
    groups. constant(xs) -> why the test cannot be computed ("" = it can)."""
    connected = [g for g, ports in (grouped_in or {}).items() if ports]
    if len(connected) == 2:
        raise ValueError(f"{where}: only 2 groups have inputs. Connect a third group, or use {two_groups} "
                         f"(Statistics ▸ Two groups) to compare two.")
    grouped = gather(grouped_in, where, fewest=3)
    values, names = load_list(p.values), group_names_of(p.group_names)
    s = samples_table(grouped, values, p.sample, load_list(p.split), names, load_map(p.pairs), where)
    out, post = many_group_results(s, sorted(grouped), overall, pairwise, where, paired=paired, ranks=ranks,
                                   effect_name=effect_name, posthoc_name=posthoc_name, size=size, constant=constant,
                                   alpha=p.alpha, correction=p.correction)
    step = {"step": where, "values": values, "sample": p.sample or "each input"}
    t0 = first_table(grouped)

    def table(df, ids):
        return TableData.from_columns(df, ids=ids, source=dict(t0.source), history=list(t0.history) + [step])

    split = [c for c in out.columns[:len(s.split)]]
    return {"out": table(out, split + ["variable"]),
            "posthoc": table(post, split + ["variable", "group A", "group B"]),
            "samples": samples_output(s, t0, step)}


def many_group_results(s: Samples, groups: list[int], overall, pairwise, where: str, *, paired: bool, ranks: bool,
                       effect_name: str, posthoc_name: str, size, constant, alpha: float,
                       correction: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(one row per overall test, one row per pair of groups of every test)."""
    center, word = (np.median, "median") if ranks else (np.mean, "mean")
    labels = [name_of(g, s.names) for g in groups]
    verb = "tends to be" if ranks else "is"
    rows, tested = [], []
    for stratum, part in s.strata():
        for value in s.values:
            if paired:
                x, _ = matched_values(s, part, value, groups, where)
                xs = list(x.T)
            else:
                v = group_values(part, value)
                xs = [v.get(g, np.array([])) for g in groups]
            if min(len(x) for x in xs) < 2:
                counts = ", ".join(f"{n}: {len(x)}" for n, x in zip(labels, xs))
                raise ValueError(f"{where}: {value}{in_text(stratum)}: "
                                 + (f"at least 2 samples with a value in every group are needed (there are {len(xs[0])})"
                                    if paired else f"each group needs at least 2 samples ({counts})")
                                 + f". {s.note().capitalize()}.")
            why = constant(xs) if constant is not None else ""
            r = Overall({}, float("nan"), float("nan"))
            if not why:
                with np.errstate(all="ignore"):
                    r = overall(xs)
                if not np.isfinite(r.p):
                    why = "the values do not vary"
            head = {"variable": value, "groups": ", ".join(labels),
                    "n": len(xs[0]) if paired else sum(len(x) for x in xs)}
            if not paired:
                head["n per group"] = ", ".join(str(len(x)) for x in xs)
            rows.append((stratum, head | r.columns | {"p": r.p, effect_name: r.effect, "effect size": size(r.effect),
                                                      "significant": "yes" if significant(r.p, alpha) else "no",
                                                      "_floor": r.smallest_p}))
            tested.append((stratum, value, xs, why))
    # a test that could not be computed has none of the test's own columns: keep the order of one that could
    order = max((list(row) for _, row in rows), key=len)
    taken = set(order) | {P_CORRECTED, SIG_CORRECTED, "conclusion"}
    df = pd.DataFrame([split_names(stratum, taken) | row for stratum, row in rows])
    df = df[[c for c in df.columns if c not in order] + order]
    df = add_correction(df, correction if len(df) > 1 else NO_CORRECTION, alpha)
    warn_too_few(df, where, alpha, correction)

    texts, post = [], []
    for (_, row), (stratum, value, xs, why) in zip(df.iterrows(), tested):
        centers = [float(center(x)) for x in xs]
        listed = ", ".join(f"{n} {fmt(c)}" for n, c in zip(labels, centers))
        p = row[P_CORRECTED] if P_CORRECTED in df.columns else row["p"]
        sig = significant(p, alpha)
        if why:
            texts.append(f"could not be computed ({why}): {value} — {word}s: {listed}. {s.note().capitalize()}.")
        else:
            head = verdict(p, alpha)
            if P_CORRECTED in df.columns:
                head = f"{correction_note(correction, len(df))}, " + head
            what = (f"{value} differs between the groups ('posthoc' says which)" if sig
                    else f"no evidence that {value} differs between the groups")
            texts.append(f"{head}: {what}; {word}s: {listed}; {row['effect size']} effect ({effect_name} = "
                         f"{fmt(row[effect_name], 2)}). {s.note().capitalize()}.")
        with np.errstate(all="ignore"):
            pairs = [(i, j, float("nan"), float("nan")) for i, j in combinations(range(len(xs)), 2)] if why \
                else pairwise(xs)
        for i, j, diff, pp in pairs:
            a, b = labels[i], labels[j]
            shown = float(center(xs[j] - xs[i])) if paired else centers[j] - centers[i]
            if not np.isfinite(pp):
                text = "could not be computed" + (f" ({why})" if why else "")
            elif significant(pp, alpha):
                text = (f"{p_text(pp)}: {value} {verb} {'higher' if diff > 0 else 'lower'} in {b} ({word} "
                        f"{fmt(centers[j])}) than in {a} ({word} {fmt(centers[i])})")
            else:
                text = f"{p_text(pp)}: no evidence that {value} differs between {a} and {b}"
            note = "" if sig or why else OVERALL_NS
            post.append((stratum, {
                "variable": value, "group A": a, "group B": b, f"{word} A": centers[i], f"{word} B": centers[j],
                (f"{word} of differences (B − A)" if paired else f"difference of {word}s (B − A)"): shown,
                "method": posthoc_name, "p (adjusted)": pp,
                "significant": "yes" if significant(pp, alpha) else "no" if np.isfinite(pp) else "n/a",
                "note": note, "conclusion": text + (f" ({note})." if note else ".")}))
    df["conclusion"] = texts
    # the split columns have the same names in both tables
    pdf = pd.DataFrame([split_names(stratum, taken) | row for stratum, row in post])
    return df.drop(columns=["_floor"]), pdf


# do the values vary? (rounding noise only: a test would give any p) ------------------------------------------
def _flat(x, scale: float) -> bool:
    return float(np.ptp(x)) <= 1e-9 * scale


def _scale(xs) -> float:
    return max(float(np.max(np.abs(np.concatenate(xs)))), 1e-300)


def all_the_same(xs) -> str:
    return "all values are the same" if _flat(np.concatenate(xs), _scale(xs)) else ""


def same_in_every_group(xs) -> str:
    x = np.column_stack(xs)
    return "every sample has the same value in all groups" if all(_flat(row, _scale(xs)) for row in x) else ""


# one-way ANOVA ----------------------------------------------------------------------------------------------
def anova(xs, equal_var: bool) -> Overall:
    """One-way ANOVA: Fisher's (equal variances) or Welch's (1951; variances may differ). eta² = the share of the
    variance that lies between the groups."""
    n = np.array([len(x) for x in xs], float)
    m = np.array([np.mean(x) for x in xs])
    k = len(xs)
    within = np.array([np.sum((x - np.mean(x)) ** 2) for x in xs])
    between = float(np.sum(n * (m - np.sum(n * m) / n.sum()) ** 2))
    eta2 = between / (between + within.sum())
    if equal_var:
        df1, df2 = k - 1.0, n.sum() - k
        f = (between / df1) / (within.sum() / df2)
    else:
        w = n / (within / (n - 1))
        lam = float(np.sum((1 - w / w.sum()) ** 2 / (n - 1)))
        df1, df2 = k - 1.0, (k ** 2 - 1) / (3 * lam)
        f = (np.sum(w * (m - np.sum(w * m) / w.sum()) ** 2) / df1) / (1 + 2 * (k - 2) / (k ** 2 - 1) * lam)
    return Overall({"F": float(f), "df 1": df1, "df 2": float(df2)}, float(stats.f.sf(f, df1, df2)), float(eta2))


def anova_constant(xs, equal_var: bool) -> str:
    flat = [_flat(x, _scale(xs)) for x in xs]
    if all(flat):
        return "the values within each group do not vary"
    if any(flat) and not equal_var:
        return ("the values of a group do not vary, which Welch's ANOVA cannot handle; the ANOVA for equal variances "
                "can")
    return ""


def tukey_pairs(xs, equal_var: bool):
    """Tukey's HSD (equal variances) or Games-Howell: every pair, corrected for the number of pairs."""
    r = stats.tukey_hsd(*xs, equal_var=equal_var)
    return [(i, j, float(np.mean(xs[j]) - np.mean(xs[i])), float(r.pvalue[i, j]))
            for i, j in combinations(range(len(xs)), 2)]


# repeated-measures ANOVA ------------------------------------------------------------------------------------
def rm_anova(xs) -> Overall:
    """One-way repeated-measures ANOVA with the Greenhouse-Geisser correction (Greenhouse & Geisser 1959: both df ×
    epsilon, 1 = the differences between any two groups vary equally). Partial eta² = groups / (groups + error)."""
    x = np.column_stack(xs)
    n, k = x.shape
    grand = x.mean()
    ss_groups = n * float(np.sum((x.mean(axis=0) - grand) ** 2))
    rest = x - x.mean(axis=0) - x.mean(axis=1, keepdims=True) + grand
    ss_error = float(np.sum(rest ** 2))
    f = (ss_groups / (k - 1)) / (ss_error / ((n - 1) * (k - 1)))
    c = rest.T @ rest                           # ∝ the covariance of the groups, centred on both sides
    eps = float(np.trace(c) ** 2 / ((k - 1) * np.sum(c * c)))
    df1, df2 = (k - 1) * eps, (k - 1) * (n - 1) * eps
    return Overall({"F": float(f), "df 1": df1, "df 2": df2, "GG epsilon": eps}, float(stats.f.sf(f, df1, df2)),
                   ss_groups / (ss_groups + ss_error))


def rm_constant(xs) -> str:
    x = np.column_stack(xs)
    rest = x - x.mean(axis=0) - x.mean(axis=1, keepdims=True) + x.mean()
    return "every sample changes by the same amount" if np.max(np.abs(rest)) <= 1e-9 * _scale(xs) else ""


def paired_t_pairs(xs):
    """Paired t-test of every pair, Holm-corrected for the number of pairs (n/a when every sample changes by the
    same amount)."""
    pairs = list(combinations(range(len(xs)), 2))
    raw = [float("nan") if _flat(xs[j] - xs[i], _scale(xs)) else float(stats.ttest_rel(xs[j], xs[i]).pvalue)
           for i, j in pairs]
    return [(i, j, float(np.mean(xs[j] - xs[i])), float(p)) for (i, j), p in zip(pairs, adjust_p(raw, HOLM))]


# counting rank arrangements -----------------------------------------------------------------------------------
def _merge(codes, ways):
    codes, where = np.unique(codes, return_inverse=True)
    return codes, np.bincount(where.ravel(), weights=ways)


def _tail(score, ways, observed) -> tuple[float, float]:
    """(share of arrangements with a score ≥ observed, share with the largest score); scores are whole numbers."""
    return float(ways[score >= observed].sum() / ways.sum()), float(ways[score == score.max()].sum() / ways.sum())


def kruskal_exact(ranks2: list[np.ndarray]) -> tuple[float, float] | None:
    """(exact p, smallest possible p) of Kruskal-Wallis from the doubled ranks (whole numbers, also with ties) of
    every group; None when there are too many arrangements. H grows with Σ (rank sum)² / n, so that is compared.
    Samples are handed out one by one; arrangements with the same group sizes and rank sums are merged."""
    n = tuple(len(r) for r in ranks2)
    counted = _kruskal_arrangements(tuple(int(r) for r in np.sort(np.concatenate(ranks2))), n)
    if counted is None:
        return None
    scale = math.lcm(*n)
    return _tail(*counted, sum(int(r.sum()) ** 2 * (scale // n_j) for r, n_j in zip(ranks2, n)))


@lru_cache(maxsize=4)   # without ties every test of the same group sizes (e.g. every band) counts the same
def _kruskal_arrangements(ranks2: tuple, n: tuple):
    """(scores, ways) of every arrangement of the sorted doubled ranks over groups of sizes n (None: too many)."""
    k, total = len(n), sum(ranks2)
    radix = [n_j + 1 for n_j in n[:-1]] + [total + 1] * (k - 1)      # sizes, rank sums; the last group follows
    if math.prod(radix) >= 2 ** 62:
        return None
    place = [math.prod(radix[:d]) for d in range(len(radix))]
    codes, ways = np.zeros(1, np.int64), np.ones(1)
    for done, rank in enumerate(ranks2):
        sizes = [(codes // place[j]) % radix[j] for j in range(k - 1)]
        parts = [(codes[ok] + place[j] + rank * place[k - 1 + j], ways[ok])
                 for j in range(k - 1) for ok in [sizes[j] < n[j]]]
        ok = done - sum(sizes) < n[-1]
        parts.append((codes[ok], ways[ok]))
        codes, ways = _merge(np.concatenate([c for c, _ in parts]), np.concatenate([w for _, w in parts]))
        if len(codes) > MAX_STATES:
            return None
    sums = [(codes // place[k - 1 + j]) % radix[k - 1 + j] for j in range(k - 1)]
    sums.append(total - sum(sums))
    scale = math.lcm(*n)
    return sum(r.astype(np.int64) ** 2 * (scale // n_j) for r, n_j in zip(sums, n)), ways


def friedman_exact(ranks2: np.ndarray) -> tuple[float, float] | None:
    """(exact p, smallest possible p) of Friedman's test from the doubled ranks (samples × groups); None when there
    are too many arrangements. Q grows with Σ (rank sum)², so that is compared."""
    ranks2 = ranks2.astype(np.int64)
    n, k = ranks2.shape
    radix = int(ranks2.sum(axis=0).max() + ranks2.max() * n + 1)
    if k > 7 or radix ** (k - 1) >= 2 ** 62:
        return None
    place = np.array([radix ** d for d in range(k - 1)], np.int64)
    codes, ways = np.zeros(1, np.int64), np.ones(1)
    for row in ranks2:
        orders = np.unique(np.array(list(permutations(row))), axis=0)   # with ties: each equally often
        if len(codes) * len(orders) > 4 * MAX_STATES:
            return None
        step = orders[:, :-1] @ place
        codes, ways = _merge((codes[:, None] + step[None, :]).ravel(), np.repeat(ways, len(orders)))
        ways /= ways.sum()
        if len(codes) > MAX_STATES:
            return None
    sums = [(codes // p) % radix for p in place]
    sums.append(int(ranks2.sum()) - sum(sums))
    return _tail(sum(r ** 2 for r in sums), ways, int(np.sum(ranks2.sum(axis=0) ** 2)))


def _doubled(ranks) -> np.ndarray:
    return np.rint(2 * np.asarray(ranks)).astype(np.int64)


# Kruskal-Wallis ---------------------------------------------------------------------------------------------
def _group_ranks(xs) -> list[np.ndarray]:
    ranks = stats.rankdata(np.concatenate(xs))
    return np.split(ranks, np.cumsum([len(x) for x in xs])[:-1])


def _with_p(name: str, stat: float, df: int, exact, effect: float) -> Overall:
    p, floor = exact if exact is not None else (float(stats.chi2.sf(stat, df)), float("nan"))
    return Overall({name: float(stat), "df": df, "p method": EXACT if exact is not None else CHI2}, p, effect, floor)


def kruskal(xs) -> Overall:
    """Kruskal-Wallis H (corrected for ties); epsilon² = H / (N − 1)."""
    h = float(stats.kruskal(*xs).statistic)
    return _with_p("H", h, len(xs) - 1, kruskal_exact([_doubled(r) for r in _group_ranks(xs)]),
                   h / (sum(len(x) for x in xs) - 1))


def dunn_pairs(xs):
    """Dunn's test (1964, corrected for ties) of every pair of mean ranks, Holm-corrected for the number of pairs."""
    ranks = _group_ranks(xs)
    n = sum(len(x) for x in xs)
    ties = np.unique(np.concatenate(xs), return_counts=True)[1]
    var = n * (n + 1) / 12 - float(np.sum(ties ** 3 - ties)) / (12 * (n - 1))
    pairs = list(combinations(range(len(xs)), 2))
    diff = [float(ranks[j].mean() - ranks[i].mean()) for i, j in pairs]
    z = [d / math.sqrt(var * (1 / len(xs[i]) + 1 / len(xs[j]))) for d, (i, j) in zip(diff, pairs)]
    return _holm_z(pairs, diff, z)


def _holm_z(pairs, diff, z):
    p = adjust_p([2 * float(stats.norm.sf(abs(v))) for v in z], HOLM)
    return [(i, j, d, float(q)) for (i, j), d, q in zip(pairs, diff, p)]


# Friedman ---------------------------------------------------------------------------------------------------
def friedman(xs) -> Overall:
    """Friedman's Q (corrected for ties); Kendall's W = Q / (n (k − 1)): 1 = every sample orders the groups alike."""
    x = np.column_stack(xs)
    n, k = x.shape
    q = float(stats.friedmanchisquare(*xs).statistic)
    return _with_p("Q", q, k - 1, friedman_exact(_doubled(stats.rankdata(x, axis=1))), q / (n * (k - 1)))


def friedman_pairs(xs):
    """Every pair of mean ranks (Dunn's way: normal, standard error √(k (k + 1) / 6n)), Holm-corrected."""
    x = np.column_stack(xs)
    n, k = x.shape
    ranks = stats.rankdata(x, axis=1).mean(axis=0)
    pairs = list(combinations(range(k), 2))
    diff = [float(ranks[j] - ranks[i]) for i, j in pairs]
    return _holm_z(pairs, diff, [d / math.sqrt(k * (k + 1) / (6 * n)) for d in diff])


__all__ = ["CHI2", "EXACT", "OVERALL_NS", "Overall", "agreement_label", "all_the_same", "anova", "anova_constant",
           "dunn_pairs", "friedman", "friedman_pairs", "kruskal", "many_group_block", "paired_t_pairs", "rm_anova",
           "rm_constant", "same_in_every_group", "share_label", "tukey_pairs"]
