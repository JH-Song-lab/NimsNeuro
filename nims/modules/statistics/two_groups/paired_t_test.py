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
from nims.modlib.internal.statistics.groups import (GroupParams, cohen_dz, describe_groups, group_fields,
                                                    group_names_of, two_group_block)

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
    plain-language conclusion. Plug partners in the same order. Open the block (Edit…) to choose."""
    def test(xa, xb):
        r = stats.ttest_rel(xb, xa)
        return float(r.statistic), float(len(xa) - 1), float(r.pvalue), cohen_dz(xa, xb)

    return two_group_block(p, inputs.get("in"), WHERE, test, paired=True, stat_name="t", effect_name="d_z")
