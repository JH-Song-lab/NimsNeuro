"""View block: Electrode map (table).

Shows one value per channel from a result table (ERP peak, band power, firing rate ...), coloured on the
probe layout (a "topomap").

Input   "in"   TableData
Output  "out"  the input unchanged (bypass), so the view can sit in the middle of a pipeline.
The window is drawn by the view widget registered under the same name (nims/gui/scopes/); right-click
a block → View ▸ Electrode map (table) opens the same window without adding a block.
"""
from __future__ import annotations

from nims.data import TableData

from . import view_block

BLOCK_NAME = "Electrode map view"

view_block(BLOCK_NAME, TableData, icon="map", old_names=["Electrode map (table)"],
           doc="One value per channel of a table coloured on the probe layout.")
