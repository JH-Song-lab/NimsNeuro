"""Block: One-way ANOVA — is the mean of a value the same in three or more independent groups?

The overall test says whether any group differs; the post-hoc test says which ones. Welch's ANOVA does not assume that
the groups vary equally (recommended, like the t-test block); the ordinary (Fisher's) ANOVA does.

Inputs: the block's input side has group sections (three at first; a new one appears when the last one is used), renamed
in the editor. Plug the result table of each recording into its group's section: every link is one input of that
group. The inputs must be the same kind of table (e.g. all from Spectral analysis).

Pick in the editor window (double-click the block): the value(s) to compare, what one sample (n) is (each input by
default: the rows of an input — channels, units … — are averaged into one value) and columns to test separately
(e.g. band).

Outputs: "out" — one row per value (and per split value) with the groups, n, F, its degrees of freedom, p, eta²
(share of the variance between the groups), its size in words, "significant" and a plain-language conclusion; several
overall tests are corrected (Holm by default). "posthoc" — one row per pair of groups: means, difference (B − A) and p
corrected for the number of pairs (Games-Howell after Welch's ANOVA, Tukey's HSD after the ordinary one). "samples" —
the values the tests used, one row per sample.
Same subjects in every group: use "Repeated-measures ANOVA". Skewed values or outliers: "Kruskal-Wallis".
"""
from __future__ import annotations

from dataclasses import dataclass

from nims.api import TableData, param, processor
from nims.modlib.internal.statistics.common import Field
from nims.modlib.internal.statistics.groups import GroupParams, describe_groups, group_fields, group_names_of
from nims.modlib.internal.statistics.many_groups import anova, anova_constant, many_group_block, tukey_pairs

BLOCK_NAME = "One-way ANOVA"
WHERE = BLOCK_NAME
PAIRED = False
CENTER = "mean"
WELCH, EQUAL = "Welch (unequal variances)", "Ordinary (equal variances)"


@dataclass
class OneWayAnovaParams(GroupParams):
    variances: str = param(WELCH, label="Variances", choices=[WELCH, EQUAL], hidden=True)


FORM = group_fields() + [
    Field("variances", "ANOVA", "choice", choices=[WELCH, EQUAL],
          help="Welch's ANOVA does not assume that all groups vary equally (recommended); the pairs are then compared "
               "with Games-Howell. The ordinary ANOVA does assume it; the pairs are compared with Tukey's HSD."),
]


def _describe(p: OneWayAnovaParams):
    return describe_groups(p) + [("test", "Welch" if p.variances == WELCH else "ordinary")]


@processor(BLOCK_NAME, inputs={"in**": TableData},
           outputs={"out": TableData, "posthoc": TableData, "samples": TableData}, params=OneWayAnovaParams,
           window=BLOCK_NAME, describe=_describe, groups=(3, None),
           group_names=lambda p: group_names_of(p.group_names))
def one_way_anova(p: OneWayAnovaParams, **inputs) -> dict:
    """Compare the mean of a value between three or more groups of inputs (Welch's or ordinary ANOVA), and which pairs of
    groups differ. Plug each group's inputs into its section. Open the block (Edit…) to choose."""
    equal = p.variances == EQUAL
    return many_group_block(p, inputs.get("in"), WHERE, lambda xs: anova(xs, equal), lambda xs: tukey_pairs(xs, equal),
                            constant=lambda xs: anova_constant(xs, equal), paired=False, ranks=False,
                            effect_name="eta²", posthoc_name="Tukey HSD" if equal else "Games-Howell",
                            two_groups="t-test")
