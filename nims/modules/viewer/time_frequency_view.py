"""View block: Epoch time-frequency view.

Shows the time-frequency image of one channel of the epochs: ERSP (power change from the baseline) or ITC
(inter-trial coherence), time from the event onset × frequency.

Input   "in"   EpochTfrData
Output  "out"  the input unchanged (bypass), so the view can sit in the middle of a pipeline.
The window is drawn by the view widget in the <this file>_window.py next to it; right-click
a block → View ▸ Epoch time-frequency view opens the same window without adding a block.
"""
from __future__ import annotations

from nims.framework.datatype import EpochTfrData

from nims.framework.core.view_blocks import view_block

BLOCK_NAME = "Time-frequency view"

view_block(BLOCK_NAME, EpochTfrData, icon="tfr",
           doc="ERSP or ITC image of one channel (time from the event × frequency).")
