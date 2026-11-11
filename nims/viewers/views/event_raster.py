"""View block: Event raster.

Shows one row per event label with a tick per event (absolute time), and a table of counts.

Input   "in"   EventData
Output  "out"  the input unchanged (bypass), so the view can sit in the middle of a pipeline.
The window is drawn by the view widget registered under the same name (nims/gui/scopes/); right-click
a block → View ▸ Event raster opens the same window without adding a block.
"""
from __future__ import annotations

from nims.data import EventData

from . import view_block

BLOCK_NAME = "Event view"

view_block(BLOCK_NAME, EventData, icon="events", old_names=["Event raster"],
           doc="One row per event label, a tick per event, with counts.")
