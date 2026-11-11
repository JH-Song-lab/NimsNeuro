"""View block: Spike waveforms.

Shows the detected spike waveforms of one channel overlaid, with their mean.

Input   "in"   SpikeData
Output  "out"  the input unchanged (bypass), so the view can sit in the middle of a pipeline.
The window is drawn by the view widget registered under the same name (nims/gui/scopes/); right-click
a block → View ▸ Spike waveforms opens the same window without adding a block.
"""
from __future__ import annotations

from nims.data import SpikeData

from . import view_block

BLOCK_NAME = "Spike waveform view"

view_block(BLOCK_NAME, SpikeData, icon="spike", old_names=["Spike waveforms"],
           doc="Spike waveforms of one channel overlaid, with their mean.")
