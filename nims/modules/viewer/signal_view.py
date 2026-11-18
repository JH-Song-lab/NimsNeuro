"""View block: Signal view — all channels (or one in detail, double-click) and the Spatial Signal tab.

Inputs  "in"       the signal to show
        "spikes?"  optional SpikeData (or ClusterData): spike boxes drawn over the traces,
                   coloured by cluster for ClusterData (legacy SpikeRegionItem)
Output  "out"      the input unchanged (bypass), so the viewer can sit in the middle of a pipeline.

Like every view block (nims/framework/core/view_blocks/) it only shows data, and it also opens as a temporary View on
any signal output (right-click a block → View ▸ Signal view) without a block on the canvas.

The block has no parameters on purpose: spacing, zoom, scroll and the selected channel are view
state kept by the window (nims/modules/viewer/signal_view_window.py). A parameter would change
the pass-through fingerprint and make every block downstream recompute for a display tweak.
"""
from __future__ import annotations

from nims.framework.core.registry import view
from nims.framework.datatype import SignalData, SpikeData

BLOCK_NAME = "Signal view"


@view(BLOCK_NAME, inputs={"in": SignalData, "spikes?": SpikeData}, outputs={"out": SignalData}, icon="traces")
def signal_viewer(p, **inputs) -> SignalData:
    """Live stacked traces / individual channels / probe surface; passes the signal through.
    Optional 'spikes' input overlays detected spikes (coloured by cluster)."""
    return inputs["in"]
