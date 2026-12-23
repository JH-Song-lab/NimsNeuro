"""Block: Spearman correlation — does one value rise or fall steadily with another (by ranks)?

Inputs: "x" and "y" grow as you plug. Plug the result table of every recording into x and choose two of its values; or,
when the second value comes from another block, plug that block's tables into y in the same order (the first x and the
first y are the same recording, and so on).

Pick in the editor window (double-click the block): X, Y (every X is tested against every Y), what one sample (a point)
is — each input by default: its rows (channels, units …) are averaged; or a column such as unit, or each row — and
columns to test separately (e.g. band; it may be in only one of the two tables).

Outputs: "out" — one row per X, Y (and split value) with n, rho (−1 … 1), p, the
strength in words, "significant" and a plain-language conclusion; several tests are corrected (Holm by default). "samples" — the points, one row each.
Only the order of the values counts: the relation need not be a straight line, and single extreme values disturb it less
than Pearson's. Up to 9 samples p is exact (every order of the ranks is counted), else the usual t approximation: the
column "p method" says which. A relation does not say that one causes the other.
"""
from __future__ import annotations

from dataclasses import dataclass

from nims.api import TableData, processor
from nims.modlib.internal.statistics.relation import (RelationParams, describe_relation, spearman, relation_block,
                                                      relation_fields)

BLOCK_NAME = "Spearman correlation"
WHERE = BLOCK_NAME


@dataclass
class SpearmanParams(RelationParams):
    pass


FORM = relation_fields()


@processor(BLOCK_NAME, inputs={"x*": TableData, "y*": TableData}, outputs={"out": TableData, "samples": TableData},
           params=SpearmanParams, window=BLOCK_NAME, describe=describe_relation)
def spearman_correlation(p: SpearmanParams, **inputs) -> dict:
    """Steadily rising or falling relation between two values over the same samples, by ranks (Spearman's rho; for curved
    relations, skewed values or outliers). Plug tables into x (and into y when the second value comes from another
    block). Open the block (Edit…) to choose."""
    return relation_block(p, inputs.get("x"), inputs.get("y"), WHERE, spearman)
