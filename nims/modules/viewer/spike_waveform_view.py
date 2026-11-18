"""View block: Spike waveforms.

Shows the detected spike waveforms of one channel overlaid, with their mean (or the mean ± SD / SEM, or their
density). Clusters: all units of the channel in their colours, one unit, or one panel per unit.

Input   "in"   SpikeData
Output  "out"  the input unchanged (bypass), so the view can sit in the middle of a pipeline.
The window is drawn by the view widget in the <this file>_window.py next to it; right-click
a block → View ▸ Spike waveforms opens the same window without adding a block.
"""
from __future__ import annotations

from nims.framework.datatype import SpikeData

from nims.framework.core.view_blocks import view_block

BLOCK_NAME = "Spike waveform view"

view_block(BLOCK_NAME, SpikeData, icon="spike",
           doc="Spike waveforms of one channel overlaid, with their mean (± SD / SEM), per unit for clusters.")
