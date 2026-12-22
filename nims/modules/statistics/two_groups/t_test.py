"""Block: t-test — compares the mean of a value between two independent groups (Welch's t-test by default).

Inputs: the block's input side has two group sections, A and B (renamed in the editor, e.g. ctrl / drug). Plug the
result table of each recording into its group's section: every link is one input of that group. The inputs must be
the same kind of table (e.g. all from Spectral analysis).

Pick in the editor window (double-click the block): the value(s) to compare, what one sample (n) is (each input by
default: the rows of an input — channels, units … — are averaged into one value) and columns to test separately
(e.g. band). Welch's t-test does not assume equal variances (recommended); Student's does.

Outputs: "out" — one row per value (and per split value) with n, means, SDs, medians, the difference (B − A), t, df,
p, Cohen's d, its size in words, "significant" and a plain-language conclusion; several tests are corrected (Holm by
default). "samples" — the values the test used, one row per sample, to look at, plot or export.
Same subjects in both groups (before / after): use "Paired t-test". Skewed values or outliers: "Mann-Whitney U".
"""
from __future__ import annotations

from dataclasses import dataclass

from scipy import stats

from nims.api import TableData, param, processor
from nims.modlib.internal.statistics.common import Field
from nims.modlib.internal.statistics.groups import (GroupParams, cohen_d, describe_groups, group_fields,
                                                    group_names_of, two_group_block)

BLOCK_NAME = "t-test"
WHERE = BLOCK_NAME
PAIRED = False
WELCH, STUDENT = "Welch (unequal variances)", "Student (equal variances)"


@dataclass
class TTestParams(GroupParams):
    variances: str = param(WELCH, label="Variances", choices=[WELCH, STUDENT], hidden=True)


FORM = group_fields() + [
    Field("variances", "t-test", "choice", choices=[WELCH, STUDENT],
          help="Welch's t-test does not assume that both groups vary equally (recommended). Student's t-test "
               "does; use it only when you know the variances are equal."),
]


def _describe(p: TTestParams):
    return describe_groups(p) + [("test", "Welch" if p.variances == WELCH else "Student")]


@processor(BLOCK_NAME, inputs={"in**": TableData}, outputs={"out": TableData, "samples": TableData},
           params=TTestParams, window=BLOCK_NAME, describe=_describe, groups=(2, 2),
           group_names=lambda p: group_names_of(p.group_names))
def t_test(p: TTestParams, **inputs) -> dict:
    """Compare the mean of a value between two groups of inputs (Welch's or Student's t-test), with Cohen's d and a
    plain-language conclusion. Plug each group's inputs into its section. Open the block (Edit…) to choose."""
    def test(xa, xb):
        r = stats.ttest_ind(xb, xa, equal_var=p.variances == STUDENT)
        return float(r.statistic), float(getattr(r, "df", len(xa) + len(xb) - 2)), float(r.pvalue), cohen_d(xa, xb)

    return two_group_block(p, inputs.get("in"), WHERE, test, paired=False, stat_name="t", effect_name="d")
