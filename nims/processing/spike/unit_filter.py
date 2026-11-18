"""Block: Unit Filter — keep only the units with the chosen curation labels.

Spike Curation labels every unit good / MUA / noise (or leaves it unsorted); the label travels with the
clusters (each unit's metrics row, "group"). Put this block between Spike Curation and the analysis (PSTH,
views, saving) to analyse e.g. only good units: the spikes of the other units are left out, the kept units
keep their numbers, labels and metrics. Spikes that were never clustered count as unsorted.
Default: everything but noise. The block's history step records what was kept and how much was removed.
"""
from __future__ import annotations

from dataclasses import dataclass

from nims.analysis.spike.curation import keep_groups
from nims.framework.core.params import param
from nims.framework.core.registry import processor
from nims.framework.core.warnings import warn
from nims.framework.datatype import ClusterData

BLOCK_NAME = "Unit Filter"


@dataclass
class UnitFilterParams:
    good: bool = param(True, label="Good units")
    mua: bool = param(True, label="MUA units", help="Multi-unit activity: several neurons in one unit")
    unsorted: bool = param(True, label="Unsorted units", help="Not labelled in Spike Curation")
    noise: bool = param(False, label="Noise units")


@processor(BLOCK_NAME, inputs={"clusters": ClusterData}, outputs={"clusters": ClusterData},
           params=UnitFilterParams, category="Spike", window="Settings form")
def unit_filter(p: UnitFilterParams, **inputs) -> dict:
    """Keep only the units whose curation label is ticked (e.g. good only). Connect Spike Curation's clusters."""
    c = inputs.get("clusters")
    if not isinstance(c, ClusterData):
        raise ValueError("Connect clusters (Spike Curation, or a saved Clusters file) to the block.")
    keep = {g for g in ("good", "mua", "unsorted", "noise") if getattr(p, g)}
    if not keep:
        raise ValueError("Tick at least one label to keep.")
    if not any(m.get("group") for m in c.metrics):
        warn("Unit Filter: the clusters have no unit labels (not curated) — every unit counts as unsorted.")
    out = keep_groups(c, keep, op=BLOCK_NAME)
    if not out.metrics:
        warn(f"Unit Filter: no unit is labelled {' / '.join(sorted(keep))} — the output is empty.")
    return {"clusters": out}
