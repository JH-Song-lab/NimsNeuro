"""Viewer block: Spike Clustering — spike sorting step 2 (detection → clustering → curation).

Clusters each channel's spikes (PCA + KMeans / GMM / Isosplit) and measures cluster quality (isolation
distance, L-ratio, silhouette). Clusters are numbered by amplitude (unit 0 = largest peak to peak), so the
colours match across channels; saved clusters keep their numbers. Every channel may have its own algorithm / cluster count / PCs; the others
use the settings for all channels (nims/modlib/internal/spike/spike_settings.py). Each channel's clusters are remembered
by the content of its waveforms, so a threshold change upstream re-clusters only the channels it changed.

Input: "spikes" from Spike Detection, or a saved Spikes / Clusters file. Saved clusters are shown as
saved (their settings are loaded into the block) until a channel is clustered again.
The window (nims/modules/processor/spike/spike_clustering_window.py) shows every channel's cluster means ± SEM, and for
the current channel each cluster's waveforms and the PCA scatter. Output: "clusters" (ClusterData).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, fields

from nims.framework.core.params import param
from nims.framework.core.registry import processor
from nims.framework.datatype import ClusterData, SpikeData

from nims.modlib.internal.spike.spike_compute import cluster_only
from nims.modlib.internal.spike.spike_settings import ALGORITHMS, settings_from_sorting, sorting_signature

BLOCK_NAME = "Spike Clustering"
MEAN, MEDIAN = "Mean ± SEM", "Median ± SEM"


@dataclass
class SpikeClusteringParams:
    op_name = BLOCK_NAME   # history step name (class attribute, not a parameter)

    algorithm: str = param("KMeans", label="Algorithm", choices=ALGORITHMS)
    n_clusters: int = param(3, label="Clusters", min=1, max=20, help="Ignored by Isosplit (automatic)",
                            show=lambda p: p.algorithm != "Isosplit")
    n_pcs: int = param(2, label="PCA components", min=1, max=10)
    cluster_all: bool = param(True, label="Cluster every channel",
                              help="Off: only the channels where Run Clustering was pressed")
    silhouette_all: bool = param(False, label="Silhouette for all channels",
                                 help="On: the output carries the silhouette of every channel (for saving or "
                                      "tables). Off: the window computes it for the channel you look at")
    cluster_channels: list = param([], label="Clustered channels", hidden=True)
    cluster_settings: dict = param({}, label="Own clustering", hidden=True)
    sorting_id: str = param("", label="Loaded clusters", hidden=True)
    # view settings (never change the result)
    channel: str = param("", label="Current channel", view=True, hidden=True)
    stat: str = param(MEAN, label="Cluster average", choices=[MEAN, MEDIAN], view=True, hidden=True)
    tab: str = param("", label="Window tab", view=True, hidden=True)   # the tab shown in the window
    map_width: int = param(0, label="Probe map plot width", view=True, hidden=True)    # px, 0 = fit the window
    map_height: int = param(0, label="Probe map plot height", view=True, hidden=True)  # px, 0 = fit the window
    # lines & colours of the window (nims/modlib/internal/windows/spike_clustering_style.py)
    colors: dict = param({}, label="Cluster colours", view=True, hidden=True)        # {"0": "#rrggbb"}, "-1": not clustered
    wave_width: float = param(0.0, label="Waveform lines", view=True, hidden=True)     # px, 0 = automatic
    wave_opacity: int = param(0, label="Waveform opacity", view=True, hidden=True)     # %, 0 = automatic
    mean_width: float = param(2.0, label="Average line", view=True, hidden=True)       # px
    mean_color: str = param("", label="Average colour", view=True, hidden=True)        # "" = dark grey
    overview_width: float = param(1.5, label="Overview lines", view=True, hidden=True)  # px
    band_opacity: int = param(27, label="± SEM band", view=True, hidden=True)          # %
    point_size: float = param(7.0, label="PCA points", view=True, hidden=True)         # px


def from_sorting(p: SpikeClusteringParams, s: SpikeData) -> dict:
    """Parameter changes that show saved clusters `s` as saved (clustering settings only)."""
    names = {f.name for f in fields(SpikeClusteringParams)}
    changes = {k: v for k, v in settings_from_sorting(p, s).items() if k in names}
    if not changes.get("cluster_channels"):        # nothing clustered in the file: cluster as set
        changes = {"sorting_id": changes["sorting_id"]}
    return changes


@processor(BLOCK_NAME, inputs={"spikes": SpikeData}, outputs={"clusters": ClusterData}, params=SpikeClusteringParams,
           window=BLOCK_NAME)
def spike_clustering(p: SpikeClusteringParams, **inputs) -> dict:
    """Spike sorting step 2: PCA + clustering per channel with quality metrics. Connect Spike Detection's
    spikes, or a saved Spikes / Clusters file (saved clusters are shown as saved)."""
    s: SpikeData | None = inputs.get("spikes")
    if isinstance(s, ClusterData) and p.sorting_id != sorting_signature(s):
        p = dataclasses.replace(p, **from_sorting(p, s))   # the window stores these in the block
    return {"clusters": cluster_only(p, s)}
