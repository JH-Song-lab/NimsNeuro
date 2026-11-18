"""View block: Spectrogram view.

Shows the spectrogram (time × frequency, dB) of one channel with a colour bar.

Input   "in"   SpectrogramData
Output  "out"  the input unchanged (bypass), so the view can sit in the middle of a pipeline.
The window is drawn by the view widget in the <this file>_window.py next to it; right-click
a block → View ▸ Spectrogram view opens the same window without adding a block.
"""
from __future__ import annotations

from nims.framework.datatype import SpectrogramData

from nims.framework.core.view_blocks import view_block

BLOCK_NAME = "Spectrogram view"

view_block(BLOCK_NAME, SpectrogramData, icon="spectrogram",
           doc="Spectrogram (time × frequency, dB) of one channel.")
