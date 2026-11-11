"""View block: Clusters view.

Shows the spike clusters of one channel: PC1 / PC2 scatter, quality table and cluster means.

Input   "in"   ClusterData
Output  "out"  the input unchanged (bypass), so the view can sit in the middle of a pipeline.
The window is drawn by the view widget registered under the same name (nims/gui/scopes/); right-click
a block → View ▸ Clusters view opens the same window without adding a block.
"""
from __future__ import annotations

from nims.data import ClusterData

from . import view_block

BLOCK_NAME = "Cluster view"

view_block(BLOCK_NAME, ClusterData, icon="scatter", old_names=["Clusters view"],
           doc="Spike clusters of one channel: PCA scatter, quality table, means.")
