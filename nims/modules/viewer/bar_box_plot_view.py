"""View block: Group plot.

Shows bars (mean ± SEM or SD) or box plots of one table column per group, with the individual values.

Input   "in"   TableData
Output  "out"  the input unchanged (bypass), so the view can sit in the middle of a pipeline.
The window is drawn by the view widget in the <this file>_window.py next to it; right-click
a block → View ▸ Group plot opens the same window without adding a block.
"""
from __future__ import annotations

from nims.framework.datatype import TableData

from nims.framework.core.view_blocks import view_block

BLOCK_NAME = "Bar / box plot view"

view_block(BLOCK_NAME, TableData, icon="bars",
           doc="Bar or box plot of a table column per group.")
