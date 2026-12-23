"""Block: Mann-Whitney U — compares a value between two independent groups by ranks (also called the Wilcoxon rank-sum
test).

Only the order of the values counts, not how far apart they are, so skewed values (firing rates, power) and single
extreme values disturb it less than a t-test.

Inputs: the block's input side has two group sections, A and B (renamed in the editor, e.g. ctrl / drug). Plug the
result table of each recording into its group's section: every link is one input of that group. The inputs must be
the same kind of table (e.g. all from Spectral analysis).

Pick in the editor window (double-click the block): the value(s) to compare, what one sample (n) is (each input by
default: the rows of an input — channels, units … — are averaged into one value) and columns to test separately
(e.g. band).

Outputs: "out" — one row per value (and per split value) with n, medians, means, the difference of the medians
(B − A), U (of B: how many pairs of one A and one B sample have the larger value in B, ties count half), p,
the rank-biserial correlation r = 2U / (nA·nB) − 1 (−1 … 1; 1 = every B above every A), its size in words,
"significant" and a plain-language conclusion; several tests are corrected (Holm by default). "samples" — the values
the test used, one row per sample.
p is exact for small groups, also with ties. Few samples cannot give a small p (3 vs 3: never below 0.1); the block
warns when nothing can be significant.
Same subjects in both groups (before / after): use "Wilcoxon signed-rank".
"""
from __future__ import annotations

from dataclasses import dataclass

from nims.api import TableData, processor
from nims.modlib.internal.statistics.groups import (GroupParams, describe_groups, group_fields, group_names_of,
                                                    mann_whitney, mann_whitney_smallest_p, two_group_block)

BLOCK_NAME = "Mann-Whitney U"
WHERE = BLOCK_NAME
PAIRED = False
CENTER = "median"


@dataclass
class MannWhitneyParams(GroupParams):
    pass


FORM = group_fields()


@processor(BLOCK_NAME, inputs={"in**": TableData}, outputs={"out": TableData, "samples": TableData},
           params=MannWhitneyParams, window=BLOCK_NAME, describe=describe_groups, groups=(2, 2),
           group_names=lambda p: group_names_of(p.group_names))
def mann_whitney_u(p: MannWhitneyParams, **inputs) -> dict:
    """Compare a value between two groups of inputs by ranks (for skewed values or outliers), with the rank-biserial
    correlation and a plain-language conclusion. Plug each group's inputs into its section. Open the block (Edit…)
    to choose."""
    return two_group_block(p, inputs.get("in"), WHERE, mann_whitney, paired=False, stat_name="U", effect_name="r",
                           ranks=True, smallest_p=mann_whitney_smallest_p)
