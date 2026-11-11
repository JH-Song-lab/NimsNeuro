"""View block: Electrode map (spectrum).

Shows the power in one frequency band per channel, coloured on the probe layout (absolute, relative or dB).

Input   "in"   SpectrumData
Output  "out"  the input unchanged (bypass), so the view can sit in the middle of a pipeline.
The window is drawn by the view widget registered under the same name (nims/gui/scopes/); right-click
a block → View ▸ Electrode map (spectrum) opens the same window without adding a block.
"""
from __future__ import annotations

from nims.data import SpectrumData

from . import view_block

BLOCK_NAME = "Spectrum map view"

view_block(BLOCK_NAME, SpectrumData, icon="map", old_names=["Electrode map (spectrum)"],
           doc="Band power per channel coloured on the probe layout.")
