"""Block: Paired t-test — compares a value between two groups made of the same subjects (before / after, two
conditions in the same animals).

Inputs: two group sections, A and B (renamed in the editor). Plug the inputs so that each input of A has its
partner in B: by default the k-th input of A is paired with the k-th input of B; the editor shows the pairs and can
change them. Inputs must be the same kind of table.

Pick in the editor window: the value(s), what one sample is (each input by default; or e.g. unit or channel — then
pairs are matched by input pair and that column, e.g. the same channel before and after) and columns to test
separately (e.g. band).

Outputs: "out" — one row per value (and per split value) with the number of pairs, means, the mean difference
(B − A), its SD, t, df, p, Cohen's d_z (mean difference / SD of the differences), "significant", the pairs used and
a plain-language conclusion; several tests are corrected (Holm by default). "samples" — the values used.
"""
from __future__ import annotations

from dataclasses import dataclass

from scipy import stats

from nims.api import TableData, processor
from nims.modlib.internal.statistics.common import load_list
from nims.modlib.internal.statistics.groups import (GroupParams, cohen_dz, describe_groups, first_table, gather,
                                                    group_fields, group_names_of, load_map, samples_output,
                                                    samples_table, two_group_results)

BLOCK_NAME = "Paired t-test"
WHERE = BLOCK_NAME
PAIRED = True


@dataclass
class PairedTTestParams(GroupParams):
    pass


FORM = group_fields(paired=True)


@processor(BLOCK_NAME, inputs={"in**": TableData}, outputs={"out": TableData, "samples": TableData},
           params=PairedTTestParams, window=BLOCK_NAME, describe=describe_groups, groups=(2, 2),
           group_names=lambda p: group_names_of(p.group_names))
def paired_t_test(p: PairedTTestParams, **inputs) -> dict:
    """Compare a value between two groups made of the same subjects (paired t-test), with Cohen's d_z and a
    plain-language conclusion. Plug partners in the same order; open the block (Edit…) to choose."""
    grouped = gather(inputs.get("in"), WHERE)
    names = group_names_of(p.group_names)
    s = samples_table(grouped, load_list(p.values), p.sample, load_list(p.split), names, load_map(p.pairs), WHERE)

    def test(xa, xb):
        if len(xa) and (xb - xa).std() == 0 and (xb - xa).mean() == 0:
            raise ValueError(f"{WHERE}: every pair has the same value in both groups.")
        r = stats.ttest_rel(xb, xa)
        return float(r.statistic), float(len(xa) - 1), float(r.pvalue), cohen_dz(xa, xb)

    df = two_group_results(s, test, WHERE, paired=True, alpha=p.alpha, correction=p.correction,
                           stat_name="t", effect_name="d_z")
    step = {"step": BLOCK_NAME, "values": load_list(p.values), "sample": p.sample or "each input"}
    t0 = first_table(grouped)
    out = TableData.from_columns(df, ids=list(s.split) + ["variable"], source=dict(t0.source),
                                 history=list(t0.history) + [step])
    return {"out": out, "samples": samples_output(s, t0, step)}
