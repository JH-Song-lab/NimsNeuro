"""Shared helper: silhouettes of one channel, computed when a quality table shows that channel.

Clustering leaves the silhouette out (it is the costliest metric) unless the block was asked for all
channels. A table asks `request(clusters, channel)`: values already in the data or computed before come
back at once; otherwise they are computed on a background thread (numba releases the GIL, so the
window stays responsive) and `ready` is emitted. Results are remembered by content
(nims/modlib/internal/spike/silhouette.py), so going back to a channel is instant.
"""
from __future__ import annotations

import threading

import numpy as np

from PySide6.QtCore import QObject, Signal

from nims.modlib.internal.spike.silhouette import cluster_silhouettes, known_silhouettes

PENDING = "…"


def channel_points(clusters, channel_id):
    """(PCA scores, labels) of a channel's clustered spikes, as the clustering used them."""
    m = clusters.mask(channel_id) & (clusters.labels >= 0)
    if clusters.features.ndim != 2 or len(clusters.features) != clusters.n_spikes:
        return np.zeros((int(m.sum()), 0)), clusters.labels[m]
    per = ((clusters.clustering or {}).get("per_channel") or {}).get(str(channel_id)) or {}
    width = int(per.get("n_pcs") or clusters.features.shape[1]) if clusters.features.ndim == 2 else 0
    return clusters.features[m][:, :width], clusters.labels[m]


class SilhouetteJobs(QObject):
    ready = Signal(object, object, object)   # (clusters object, channel id, {label: mean silhouette})

    def __init__(self, parent=None):
        super().__init__(parent)
        self._running: set = set()

    def request(self, clusters, channel_id) -> dict | None:
        """{label: value} now, or None while it is being computed (then `ready` follows)."""
        rows = [r for r in clusters.metrics if r.get("channel") == channel_id]
        if rows and all(r.get("sil") is not None for r in rows):
            return {int(r["label"]): r["sil"] for r in rows}
        pcs, lab = channel_points(clusters, channel_id)
        if len(lab) < 2:
            return {}
        if pcs.ndim != 2 or pcs.shape[1] == 0:   # no PCA scores (e.g. units read from a file): no value, not "…"
            return {int(k): None for k in np.unique(lab)}
        known = known_silhouettes(pcs, lab)
        if known is not None:
            return known
        key = (id(clusters), channel_id)
        if key not in self._running:
            self._running.add(key)
            threading.Thread(target=self._run, args=(clusters, channel_id, pcs, lab, key), daemon=True,
                             name="nims-silhouette").start()
        return None

    def _run(self, clusters, channel_id, pcs, lab, key):
        try:
            values = cluster_silhouettes(pcs, lab)
        except Exception:
            values = {}
        self._running.discard(key)
        try:
            self.ready.emit(clusters, channel_id, values)
        except RuntimeError:  # the window was closed meanwhile
            pass
