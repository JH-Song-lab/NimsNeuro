"""View block: Table view.

Shows a result table (rows × columns), sortable by clicking a column header.

Input   "in"   TableData
Output  "out"  the input unchanged (bypass), so the view can sit in the middle of a pipeline.
The window is drawn by the view widget registered under the same name (nims/framework/gui/scopes/); right-click
a block → View ▸ Table view opens the same window without adding a block.
"""
from __future__ import annotations

from nims.framework.datatype import TableData

from . import view_block

BLOCK_NAME = "Table view"

view_block(BLOCK_NAME, TableData, icon="table",
           doc="Result table, sortable by column.")
