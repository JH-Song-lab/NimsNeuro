"""View block: Spectrum view.

Shows the power spectrum (PSD, dB) of one channel and a bar chart of its band powers.

Input   "in"   SpectrumData
Output  "out"  the input unchanged (bypass), so the view can sit in the middle of a pipeline.
The window is drawn by the view widget in the <this file>_window.py next to it; right-click
a block → View ▸ Spectrum view opens the same window without adding a block.
"""
from __future__ import annotations

from nims.framework.datatype import SpectrumData

from nims.framework.core.view_blocks import view_block

BLOCK_NAME = "Spectrum view"

view_block(BLOCK_NAME, SpectrumData, icon="spectrum",
           doc="Power spectrum (dB) of one channel and its band powers.")
