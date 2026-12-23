"""Block: Pearson correlation — do two values lie on a straight line (when one is higher, is the other higher or lower)?

Inputs: "x" and "y" grow as you plug. Plug the result table of every recording into x and choose two of its values; or,
when the second value comes from another block, plug that block's tables into y in the same order (the first x and the
first y are the same recording, and so on).

Pick in the editor window (double-click the block): X, Y (every X is tested against every Y), what one sample (a point)
is — each input by default: its rows (channels, units …) are averaged; or a column such as unit, or each row — and
columns to test separately (e.g. band; it may be in only one of the two tables).

Outputs: "out" — one row per X, Y (and split value) with n, r (−1 … 1), its 95 %
confidence interval, the slope and intercept of the line, p, the strength in words, "significant" and a plain-language
conclusion; several tests are corrected (Holm by default). "samples" — the points, one row each.
A relation does not say that one causes the other. A curved relation, skewed values or outliers: "Spearman correlation".
"""
from __future__ import annotations

from dataclasses import dataclass

from nims.api import TableData, processor
from nims.modlib.internal.statistics.relation import (RelationParams, describe_relation, pearson, relation_block,
                                                      relation_fields)

BLOCK_NAME = "Pearson correlation"
WHERE = BLOCK_NAME


@dataclass
class PearsonParams(RelationParams):
    pass


FORM = relation_fields()


@processor(BLOCK_NAME, inputs={"x*": TableData, "y*": TableData}, outputs={"out": TableData, "samples": TableData},
           params=PearsonParams, window=BLOCK_NAME, describe=describe_relation)
def pearson_correlation(p: PearsonParams, **inputs) -> dict:
    """Straight-line relation between two values over the same samples (Pearson's r), with a plain-language conclusion.
    Plug tables into x (and into y when the second value comes from another block). Open the block (Edit…) to choose."""
    return relation_block(p, inputs.get("x"), inputs.get("y"), WHERE, pearson)
