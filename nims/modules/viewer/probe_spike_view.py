"""View block: Spike geometry.

Shows the spike waveforms of every channel laid out like the probe; click one to see it large.

Input   "in"   SpikeData
Output  "out"  the input unchanged (bypass), so the view can sit in the middle of a pipeline.
The window is drawn by the view widget in the <this file>_window.py next to it; right-click
a block → View ▸ Spike geometry opens the same window without adding a block.
"""
from __future__ import annotations

from nims.framework.datatype import SpikeData

from nims.framework.core.view_blocks import view_block

BLOCK_NAME = "Probe spike view"

view_block(BLOCK_NAME, SpikeData, icon="probe",
           doc="Spike waveforms of every channel laid out like the probe.")
