"""Viewer block: Spike Viewer — the legacy "Spike analysis" tab as a live block.

Inputs a continuous signal, detects spikes (legacy threshold detection) and, when clustering is
on, clusters them (PCA + KMeans / GMM / Isosplit with quality metrics). The live window
(nims/gui/viewers/spike_viewer_window.py) draws the selected channel with draggable threshold
lines, the spike scope, the probe-layout grid, a per-channel overview and the clustering results.

Per channel: every channel may have its own threshold (fixed µV or a multiple of its noise σ) and its
own clustering settings; the others use the settings for all channels (nims/viewers/spike_settings.py).
Changing one channel recomputes that channel only (nims/viewers/spike_compute.py).

Saving and loading a sorting: connect "clusters" (or "spikes") to a Save block (NIMS .npz, NWB or
MATLAB keep everything). Connecting that file (data block, or a Save block without input) to the
"sorting" port shows it again exactly as saved — thresholds, spikes and clusters are not recomputed
until a channel is edited. The recording on "in" is needed only to edit channels.

Outputs: "spikes" (SpikeData) always, "clusters" (ClusterData) only while clustering is enabled.
Heavy work happens here (worker thread, fingerprint cache); the window only draws.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from nims.core.params import param
from nims.core.registry import viewer
from nims.data import ClusterData, SignalData, SpikeData
from nims.analysis.spike.detect import SpikeDetectParams
from nims.analysis.spike.threshold import BOTH, HIGH, LOW

from .spike_compute import compute
from .spike_settings import ALGORITHMS, MAD, METHODS, UV, channel_matters, settings_from_sorting, sorting_signature


@dataclass
class SpikeViewerParams:
    # detection (legacy nSpikeDetectWidget): the settings for all channels
    method: str = param(UV, label="Threshold unit", choices=METHODS,
                        help="µV: fixed value. MAD: multiple of each channel's noise σ = median(|x|) / 0.6745, "
                             "so every channel gets a threshold that fits its own noise level")
    mode: str = param(LOW, label="Threshold", choices=[LOW, HIGH, BOTH],
                      help="Low: negative spikes, High: positive, Both: either direction")
    high: float = param(50.0, label="High threshold (µV)", min=-1e9,
                        show=lambda p: p.method == UV and p.mode != LOW)
    low: float = param(-50.0, label="Low threshold (µV)", min=-1e9,
                       show=lambda p: p.method == UV and p.mode != HIGH)
    high_sd: float = param(4.5, label="High threshold (× σ)", min=-1e3, max=1e3, step=0.5,
                           show=lambda p: p.method == MAD and p.mode != LOW)
    low_sd: float = param(-4.5, label="Low threshold (× σ)", min=-1e3, max=1e3, step=0.5,
                          show=lambda p: p.method == MAD and p.mode != HIGH)
    merge_ms: float = param(3.0, label="Merge window (ms)", min=0.0, help="Used in Both mode")
    pre_ms: float = param(2.0, label="Pre interval (ms)", min=0.0)
    post_ms: float = param(2.0, label="Post interval (ms)", min=0.0)
    all_channels: bool = param(True, label="Detect on all channels",
                               help="Off: detect only on the shown channel (legacy default)")
    channel: str = param("", label="Shown channel", help="Channel id shown in the window (empty = first)",
                         view=lambda p: not channel_matters(p))
    # per-channel thresholds, edited in the window: {"3": {"method", "mode", "high", "low", ...}}
    thresholds: dict = param({}, label="Own thresholds", hidden=True)
    # clustering (legacy nClusteringWidget): the settings for all channels
    clustering: bool = param(False, label="Clustering")
    algorithm: str = param("KMeans", label="Algorithm", choices=ALGORITHMS)
    n_clusters: int = param(3, label="Clusters", min=1, max=20, help="Ignored by Isosplit (automatic)")
    n_pcs: int = param(2, label="PCA components", min=1, max=10)
    cluster_all: bool = param(False, label="Cluster all channels",
                              help="Off: cluster the channels where Run Clustering was pressed (faster)")
    silhouette_all: bool = param(False, label="Silhouette for all channels", show=lambda p: p.clustering,
                                 help="On: the output carries the silhouette of every clustered channel (for saving "
                                      "or tables). Off: the window computes it for the channel you look at")
    cluster_channels: list = param([], label="Clustered channels", hidden=True)
    cluster_settings: dict = param({}, label="Own clustering", hidden=True)
    # id of the saved sorting these settings were loaded from (see settings_from_sorting)
    sorting_id: str = param("", label="Loaded sorting", hidden=True)


def detection_params(p: SpikeViewerParams, channel=None) -> SpikeDetectParams:
    """Settings for all channels as Spike-Detect parameters (µV thresholds)."""
    return SpikeDetectParams(mode=p.mode, high=p.high, low=p.low, merge_ms=p.merge_ms, pre_ms=p.pre_ms,
                             post_ms=p.post_ms, channels="all" if channel is None else str(channel))


def _outputs(p: SpikeViewerParams) -> dict:
    return {"spikes": SpikeData, "clusters": ClusterData} if p.clustering else {"spikes": SpikeData}


@viewer("Spike Viewer", inputs={"in?": SignalData, "sorting?": SpikeData},
        outputs={"spikes": SpikeData, "clusters": ClusterData},
        outputs_fn=_outputs, params=SpikeViewerParams, category="Spike")
def spike_viewer(p: SpikeViewerParams, **inputs) -> dict:
    """Live spike analysis: per-channel thresholds (drag the lines), spike scope, probe layout, clustering.
    Connect a saved sorting to "sorting" to see it again as it was saved."""
    x: SignalData | None = inputs.get("in")
    s: SpikeData | None = inputs.get("sorting")
    if s is not None and p.sorting_id != sorting_signature(s):
        # a sorting the settings were not loaded from yet (the window loads them): show it as it is,
        # keeping the block's outputs (clustering on / off) until then
        loaded = settings_from_sorting(p, s)
        if not loaded["clustering"]:
            for k in ("cluster_all", "cluster_channels", "cluster_settings"):
                loaded.pop(k)
        p = dataclasses.replace(p, **dict(loaded, clustering=p.clustering))
    return compute(p, x, s)
