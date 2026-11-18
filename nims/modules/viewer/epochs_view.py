"""View block: Epochs view.

Shows the epochs of one channel overlaid (thin) with their average (thick), time 0 = event onset; optionally
every epoch as an image row, or the average of each event label in its own colour.

Input   "in"   EpochedData
Output  "out"  the input unchanged (bypass), so the view can sit in the middle of a pipeline.
The window is drawn by the view widget in the <this file>_window.py next to it; right-click
a block → View ▸ Epochs view opens the same window without adding a block.
"""
from __future__ import annotations

from nims.framework.datatype import EpochedData

from nims.framework.core.view_blocks import view_block

BLOCK_NAME = "Epochs view"

view_block(BLOCK_NAME, EpochedData, icon="epochs",
           doc="Epochs of one channel overlaid with their average; compare event labels.")
