"""View block: Spike geometry.

Shows the spike waveforms of every channel laid out like the probe; click one to see it large.

Input   "in"   SpikeData
Output  "out"  the input unchanged (bypass), so the view can sit in the middle of a pipeline.
The window is drawn by the view widget registered under the same name (nims/gui/scopes/); right-click
a block → View ▸ Spike geometry opens the same window without adding a block.
"""
from __future__ import annotations

from nims.data import SpikeData

from . import view_block

BLOCK_NAME = "Probe spike view"

view_block(BLOCK_NAME, SpikeData, icon="probe", old_names=["Spike geometry"],
           doc="Spike waveforms of every channel laid out like the probe.")
