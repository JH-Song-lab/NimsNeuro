"""Block: Friedman — compares a value between three or more conditions of the same subjects by ranks.

In every subject the conditions are put in order; only that order counts, so skewed values and single extreme values
disturb it less than a repeated-measures ANOVA. The overall test says whether any condition differs; the post-hoc test
says which ones.

Inputs: one group section per condition (three at first; a new one appears when the last one is used), renamed in the
editor. Plug the inputs in the same order into every section: by default the k-th input of every group is the same
subject; the editor shows the pairs and can change them. Subjects that miss a condition are left out (with a warning).

Pick in the editor window (double-click the block): the value(s) to compare, what one sample (n) is (each input by
default: the rows of an input — channels, units … — are averaged into one value) and columns to test separately
(e.g. band).

Outputs: "out" — one row per value (and per split value) with the
groups, n (subjects), Q, df, p, Kendall's W = Q / (n (k − 1)) (1 = every subject has the same order), its size in words,
"significant" and a plain-language conclusion; several overall tests are corrected (Holm by default).
"posthoc" — one row per pair of groups: medians, median of the differences (B − A) and p from the mean ranks (Dunn's
way), Holm-corrected for the number of pairs. "samples" — the values the tests used, one row per sample.
With few subjects p is exact (every arrangement of the ranks is counted), else the usual chi-square approximation: the
column "p method" says which.
Different subjects in the groups: use "Kruskal-Wallis".
"""
from __future__ import annotations

from dataclasses import dataclass

from nims.api import TableData, processor
from nims.modlib.internal.statistics.groups import GroupParams, describe_groups, group_fields, group_names_of
from nims.modlib.internal.statistics.many_groups import (agreement_label, friedman as friedman_test, friedman_pairs,
                                                         many_group_block, same_in_every_group)

BLOCK_NAME = "Friedman"
WHERE = BLOCK_NAME
PAIRED = True
CENTER = "median"


@dataclass
class FriedmanParams(GroupParams):
    pass


FORM = group_fields(paired=True)


@processor(BLOCK_NAME, inputs={"in**": TableData},
           outputs={"out": TableData, "posthoc": TableData, "samples": TableData}, params=FriedmanParams,
           window=BLOCK_NAME, describe=describe_groups, groups=(3, None),
           group_names=lambda p: group_names_of(p.group_names))
def friedman(p: FriedmanParams, **inputs) -> dict:
    """Compare a value between three or more conditions of the same subjects by ranks (for skewed values or outliers), and
    which pairs of conditions differ. Plug the subjects in the same order into every section. Open the block (Edit…)
    to choose."""
    return many_group_block(p, inputs.get("in"), WHERE, friedman_test, friedman_pairs, constant=same_in_every_group,
                            paired=True, ranks=True, effect_name="W", size=agreement_label,
                            posthoc_name="Mean ranks (Dunn, Holm)", two_groups="Wilcoxon signed-rank")
