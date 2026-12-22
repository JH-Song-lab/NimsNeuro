"""Block: Wilcoxon signed-rank — compares a value between two groups made of the same subjects (before / after, two
conditions in the same animals) by the ranks of the changes.

Only the order of the changes counts, not how large they are, so single extreme changes disturb it less than a paired
t-test.

Inputs: two group sections, A and B (renamed in the editor). Plug the inputs so that each input of A has its
partner in B: by default the k-th input of A is paired with the k-th input of B; the editor shows the pairs and can
change them. Inputs must be the same kind of table.

Pick in the editor window: the value(s), what one sample is (each input by default; or e.g. unit or channel — then
pairs are matched by input pair and that column, e.g. the same channel before and after) and columns to test
separately (e.g. band).

Outputs: "out" — one row per value (and per split value) with the number of pairs, medians, means, the median of the
differences (B − A), W (the smaller rank sum of the rises and the falls), p, the rank-biserial correlation r = (rises −
falls) / all ranks (−1 … 1; 1 = every pair rises), its size in words, "significant", the pairs used and a
plain-language conclusion; several tests are corrected (Holm by default). "samples" — the values used.
Pairs with exactly the same value in both groups do not count in W and p (Wilcoxon's way). Few pairs cannot give a
small p (5 pairs: never below 0.0625); the block warns when nothing can be significant.
"""
from __future__ import annotations

from dataclasses import dataclass

from nims.api import TableData, processor
from nims.modlib.internal.statistics.groups import (GroupParams, describe_groups, group_fields, group_names_of,
                                                    two_group_block, wilcoxon_signed, wilcoxon_smallest_p)

BLOCK_NAME = "Wilcoxon signed-rank"
WHERE = BLOCK_NAME
PAIRED = True
CENTER = "median"


@dataclass
class WilcoxonParams(GroupParams):
    pass


FORM = group_fields(paired=True)


@processor(BLOCK_NAME, inputs={"in**": TableData}, outputs={"out": TableData, "samples": TableData},
           params=WilcoxonParams, window=BLOCK_NAME, describe=describe_groups, groups=(2, 2),
           group_names=lambda p: group_names_of(p.group_names))
def wilcoxon_signed_rank(p: WilcoxonParams, **inputs) -> dict:
    """Compare a value between two groups made of the same subjects by the ranks of the changes (for skewed values or
    outliers), with the rank-biserial correlation and a plain-language conclusion. Plug partners in the same order.
    Open the block (Edit…) to choose."""
    return two_group_block(p, inputs.get("in"), WHERE, wilcoxon_signed, paired=True, stat_name="W", effect_name="r",
                           ranks=True, smallest_p=wilcoxon_smallest_p)
