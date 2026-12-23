"""Block: Kruskal-Wallis — compares a value between three or more independent groups by ranks.

Only the order of the values counts, not how far apart they are, so skewed values (firing rates, power) and single
extreme values disturb it less than an ANOVA. The overall test says whether any group differs; the post-hoc test says
which ones.

Inputs: the block's input side has group sections (three at first; a new one appears when the last one is used), renamed
in the editor. Plug the result table of each recording into its group's section: every link is one input of that
group. The inputs must be the same kind of table (e.g. all from Spectral analysis).

Pick in the editor window (double-click the block): the value(s) to compare, what one sample (n) is (each input by
default: the rows of an input — channels, units … — are averaged into one value) and columns to test separately
(e.g. band).

Outputs: "out" — one row per value (and per split value) with the
groups, n, H, df, p, epsilon² = H / (N − 1), its size in words,
"significant" and a plain-language conclusion; several overall tests are corrected (Holm by default).
"posthoc" — one row per pair of groups: medians, difference (B − A) and p of Dunn's test, Holm-corrected for the
number of pairs. "samples" — the values the tests used, one row per sample.
With few samples p is exact (every arrangement of the ranks is counted), else the usual chi-square approximation: the
column "p method" says which.
Same subjects in every group: use "Friedman".
"""
from __future__ import annotations

from dataclasses import dataclass

from nims.api import TableData, processor
from nims.modlib.internal.statistics.groups import GroupParams, describe_groups, group_fields, group_names_of
from nims.modlib.internal.statistics.many_groups import all_the_same, dunn_pairs, kruskal, many_group_block

BLOCK_NAME = "Kruskal-Wallis"
WHERE = BLOCK_NAME
PAIRED = False
CENTER = "median"


@dataclass
class KruskalWallisParams(GroupParams):
    pass


FORM = group_fields()


@processor(BLOCK_NAME, inputs={"in**": TableData},
           outputs={"out": TableData, "posthoc": TableData, "samples": TableData}, params=KruskalWallisParams,
           window=BLOCK_NAME, describe=describe_groups, groups=(3, None),
           group_names=lambda p: group_names_of(p.group_names))
def kruskal_wallis(p: KruskalWallisParams, **inputs) -> dict:
    """Compare a value between three or more groups of inputs by ranks (for skewed values or outliers), and which pairs of
    groups differ (Dunn's test). Plug each group's inputs into its section. Open the block (Edit…) to choose."""
    return many_group_block(p, inputs.get("in"), WHERE, kruskal, dunn_pairs, constant=all_the_same, paired=False,
                            ranks=True, effect_name="epsilon²", posthoc_name="Dunn (Holm)",
                            two_groups="Mann-Whitney U")
