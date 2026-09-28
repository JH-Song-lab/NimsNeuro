"""Viewer block: Spike Viewer — the legacy "Spike analysis" tab as a live block.

Inputs a continuous signal, detects spikes (legacy threshold detection) and, when clustering is
on, clusters them (PCA + KMeans / GMM / Isosplit with quality metrics). The live window
(nims/gui/viewers/spike_viewer_window.py) draws the selected channel with draggable threshold
lines, the spike scope, the probe-layout grid and the clustering results.

Outputs: "spikes" (SpikeData) always, "clusters" (ClusterData) only while clustering is enabled.
Heavy work happens here (worker thread, fingerprint cache); the window only draws.
"""
from __future__ import annotations

import threading
import weakref
from collections import OrderedDict
from dataclasses import dataclass

from nims.core.params import param
from nims.core.registry import viewer
from nims.data import ClusterData, SignalData, SpikeData
from nims.processing.spike.cluster import cluster_spikes
from nims.processing.spike.detect import SpikeDetectParams, detect_spikes
from nims.processing.spike.threshold import BOTH, HIGH, LOW

ALGORITHMS = ["KMeans", "GMM", "Isosplit"]


@dataclass
class SpikeViewerParams:
    # detection (legacy nSpikeDetectWidget)
    mode: str = param(LOW, label="Threshold", choices=[LOW, HIGH, BOTH],
                      help="Low: negative spikes, High: positive, Both: either direction")
    high: float = param(50.0, label="High threshold (µV)", min=-1e9)
    low: float = param(-50.0, label="Low threshold (µV)", min=-1e9)
    merge_ms: float = param(3.0, label="Merge window (ms)", min=0.0, help="Used in Both mode")
    pre_ms: float = param(2.0, label="Pre interval (ms)", min=0.0)
    post_ms: float = param(2.0, label="Post interval (ms)", min=0.0)
    all_channels: bool = param(True, label="Apply to all channels",
                               help="Off: detect only on the shown channel (legacy default)")
    channel: str = param("", label="Shown channel", help="Channel id shown in the window (empty = first)",
                         view=lambda p: p.all_channels and (not p.clustering or p.cluster_all))
    # clustering (legacy nClusteringWidget)
    clustering: bool = param(False, label="Clustering")
    algorithm: str = param("KMeans", label="Algorithm", choices=ALGORITHMS)
    n_clusters: int = param(3, label="Clusters", min=1, max=20, help="Ignored by Isosplit (automatic)")
    n_pcs: int = param(2, label="PCA components", min=1, max=10)
    cluster_all: bool = param(False, label="Cluster all channels",
                              help="Off: cluster only the shown channel (legacy behaviour, faster)")


def resolve_channel(x, text: str):
    """Channel id named by `text` (compared as text), or the first channel."""
    text = str(text or "").strip()
    for c in x.channels:
        if str(c) == text:
            return c
    return x.channels[0] if x.channels else None


def detection_params(p: SpikeViewerParams, channel=None) -> SpikeDetectParams:
    return SpikeDetectParams(mode=p.mode, high=p.high, low=p.low, merge_ms=p.merge_ms, pre_ms=p.pre_ms,
                             post_ms=p.post_ms, channels="all" if channel is None else str(channel))


# Small memo so that browsing channels (which changes the `channel` parameter, hence the block's
# fingerprint) does not re-run detection/clustering whose result does not depend on the channel.
_MEMO: OrderedDict = OrderedDict()
_MEMO_SIZE = 8
_memo_lock = threading.Lock()


def _memo(source, key: tuple, fn):
    full = (id(source),) + key
    with _memo_lock:
        hit = _MEMO.get(full)
        if hit is not None and hit[0]() is source:
            _MEMO.move_to_end(full)
            return hit[1]
    value = fn()
    with _memo_lock:
        _MEMO[full] = (weakref.ref(source), value)
        while len(_MEMO) > _MEMO_SIZE:
            _MEMO.popitem(last=False)
    return value


def _outputs(p: SpikeViewerParams) -> dict:
    return {"spikes": SpikeData, "clusters": ClusterData} if p.clustering else {"spikes": SpikeData}


@viewer("Spike Viewer", inputs={"in": SignalData}, outputs={"spikes": SpikeData, "clusters": ClusterData},
        outputs_fn=_outputs, params=SpikeViewerParams, category="Spike")
def spike_viewer(p: SpikeViewerParams, **inputs) -> dict:
    """Live spike analysis: detection with draggable thresholds, spike scope, probe layout, clustering."""
    x: SignalData = inputs["in"]
    if not x.channels:
        raise ValueError("The input signal has no channels.")
    ch = resolve_channel(x, p.channel)
    only = None if p.all_channels else ch
    det = detection_params(p, only)
    rows = list(range(x.n_channels)) if only is None else [x.row_of(ch)]
    key = (det.mode, det.high, det.low, det.merge_ms, det.pre_ms, det.post_ms, tuple(rows))
    spikes = _memo(x, ("detect",) + key, lambda: detect_spikes(x, det, rows, op="Spike Viewer"))
    out = {"spikes": spikes}
    if p.clustering:
        chans = None if p.cluster_all else [ch]
        settings = dict(algorithm=p.algorithm, n_clusters=p.n_clusters, n_pcs=p.n_pcs,
                        channels="all" if chans is None else str(ch))
        ckey = ("cluster", p.algorithm, p.n_clusters, p.n_pcs, None if chans is None else str(ch))
        out["clusters"] = _memo(spikes, ckey, lambda: cluster_spikes(
            spikes, p.algorithm, p.n_clusters, p.n_pcs, channels=chans, clustering=settings, op="Spike Viewer"))
    return out
