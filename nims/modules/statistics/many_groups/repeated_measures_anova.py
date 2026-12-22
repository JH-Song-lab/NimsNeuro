"""Block: Repeated-measures ANOVA — is the mean of a value the same in three or more conditions of
the same subjects (before / just after / 1 h after, doses in the same animals)?

Differences between the subjects themselves are taken out, so changes within them are found more easily. The overall test
says whether any condition differs; the post-hoc test says which ones.

Inputs: one group section per condition (three at first; a new one appears when the last one is used), renamed in the
editor. Plug the inputs in the same order into every section: by default the k-th input of every group is the same
subject; the editor shows the pairs and can change them. Subjects that miss a condition are left out (with a warning).

Pick in the editor window (double-click the block): the value(s) to compare, what one sample (n) is (each input by
default: the rows of an input — channels, units … — are averaged into one value) and columns to test separately
(e.g. band).

Outputs: "out" — one row per value (and per split value) with the
groups, n (subjects), F, its degrees of freedom and p with the Greenhouse-Geisser correction, its epsilon (1 = nothing to
correct), partial eta², its size in words,
"significant" and a plain-language conclusion; several overall tests are corrected (Holm by default).
"posthoc" — one row per pair of groups: means, mean difference (B − A) and p of a paired t-test, Holm-corrected for
the number of pairs. "samples" — the values the tests used, one row per sample.
Different subjects in the groups: use "One-way ANOVA". Skewed values or outliers: "Friedman".
"""
from __future__ import annotations

from dataclasses import dataclass

from nims.api import TableData, processor
from nims.modlib.internal.statistics.groups import GroupParams, describe_groups, group_fields, group_names_of
from nims.modlib.internal.statistics.many_groups import many_group_block, paired_t_pairs, rm_anova, rm_constant

BLOCK_NAME = "Repeated-measures ANOVA"
WHERE = BLOCK_NAME
PAIRED = True
CENTER = "mean"


@dataclass
class RepeatedMeasuresAnovaParams(GroupParams):
    pass


FORM = group_fields(paired=True)


@processor(BLOCK_NAME, inputs={"in**": TableData},
           outputs={"out": TableData, "posthoc": TableData, "samples": TableData}, params=RepeatedMeasuresAnovaParams,
           window=BLOCK_NAME, describe=describe_groups, groups=(3, None),
           group_names=lambda p: group_names_of(p.group_names))
def repeated_measures_anova(p: RepeatedMeasuresAnovaParams, **inputs) -> dict:
    """Compare the mean of a value between three or more conditions of the same subjects, and which pairs of conditions
    differ. Plug the subjects in the same order into every section. Open the block (Edit…) to choose."""
    return many_group_block(p, inputs.get("in"), WHERE, rm_anova, paired_t_pairs, constant=rm_constant, paired=True,
                            ranks=False, effect_name="partial eta²", posthoc_name="Paired t-test (Holm)",
                            two_groups="Paired t-test")
