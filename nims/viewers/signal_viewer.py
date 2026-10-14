"""Viewer block: Signal Viewer — all channels (or one in detail, double-click) and the Spatial Signal tab.

Inputs  "in"       the signal to show
        "spikes?"  optional SpikeData (or ClusterData): spike boxes drawn over the traces,
                   coloured by cluster for ClusterData (legacy SpikeRegionItem)
Output  "out"      the input unchanged, so the viewer can sit in the middle of a pipeline.

The block has no parameters on purpose: spacing, zoom, scroll and the selected channel are view
state kept by the window (nims/gui/viewers/signal_viewer_window.py). A parameter would change
the pass-through fingerprint and make every block downstream recompute for a display tweak.
"""
from __future__ import annotations

from nims.core.registry import viewer
from nims.data import SignalData, SpikeData

BLOCK_NAME = "Signal Viewer"


@viewer(BLOCK_NAME, inputs={"in": SignalData, "spikes?": SpikeData}, outputs={"out": SignalData},
        category="Viewer")
def signal_viewer(p, **inputs) -> SignalData:
    """Live stacked traces / individual channels / probe surface; passes the signal through.
    Optional 'spikes' input overlays detected spikes (coloured by cluster)."""
    return inputs["in"]
