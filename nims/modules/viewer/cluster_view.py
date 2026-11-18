"""View block: Clusters view.

Shows the spike clusters of one channel: PC1 / PC2 scatter, quality table and cluster means.

Input   "in"   ClusterData
Output  "out"  the input unchanged (bypass), so the view can sit in the middle of a pipeline.
The window is drawn by the view widget in the <this file>_window.py next to it; right-click
a block → View ▸ Clusters view opens the same window without adding a block.
"""
from __future__ import annotations

from nims.framework.datatype import ClusterData

from nims.framework.core.view_blocks import view_block

BLOCK_NAME = "Cluster view"

view_block(BLOCK_NAME, ClusterData, icon="scatter",
           doc="Spike clusters of one channel: PCA scatter, quality table, means.")
