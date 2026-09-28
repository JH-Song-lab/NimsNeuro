"""Live window of the "Spike Viewer" block — the legacy "Spike analysis" tab (UItest.nSpikeAnalysisWidget).

Layout (like the legacy tab, with the detection panel of the legacy sidebar on the left):

    [detection panel] | single-channel trace (+ scrollbar, draggable thresholds, spike boxes) | tabs:
                      | spike scope (waveforms + mean + "Peak to peak")                        |  Geometric Spikes
                                                                                               |  Clustering

Everything shown comes from the block (input signal + "spikes"/"clusters" outputs, computed in the
worker). Edits (panel, threshold drag, Run Clustering, channel clicks) only change block parameters
with set_params(); the live controller recomputes and calls on_data() again.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSplitter, QTabWidget, QVBoxLayout, QWidget

from nims.data import ClusterData
from nims.viewers.spike_viewer import resolve_channel

from ..scopes.plot_helpers import channel_color
from ..scopes.spike_plot import SpikePlot
from .base import ViewerWindow
from .registry import register_window
from .spike_viewer_clustering import ClusteringPanel
from .spike_viewer_geometry import GeometryGrid
from .spike_viewer_panel import DetectionPanel
from .spike_viewer_trace import SpikeTrace


@register_window("Spike Viewer")
class SpikeViewerWindow(ViewerWindow):
    wants_inputs = True
    wants_outputs = True

    def build(self, body: QWidget):
        self.signal = None        # input SignalData
        self.spikes = None        # "spikes" output
        self.clusters = None      # "clusters" output (None while clustering is off)
        self.channel = None       # shown channel id
        self._trace_key = None    # (signal id, channel) currently drawn in the trace
        self._grid_key = None     # id of the spike object drawn in the geometry grid
        self._table_channel = None  # channel whose cluster check boxes are shown
        self.mean_items: dict[int, object] = {}

        self.panel = DetectionPanel()
        self.panel.setFixedWidth(250)
        self.panel.changed.connect(lambda changes: self.set_params(**changes))
        self.panel.channelPicked.connect(self.pick_channel)
        self.panel.runPressed.connect(self.refresh)

        self.info = QLabel("")
        self.info.setStyleSheet("color:#37474f; padding:2px 4px;")
        self.trace = SpikeTrace()
        self.trace.thresholdMoved.connect(self.panel.show_threshold)
        self.trace.thresholdFinished.connect(self.on_threshold_drag_finished)
        self.scope = SpikePlot()

        self.geometry = GeometryGrid()
        self.geometry.channelClicked.connect(self.pick_channel)
        self.clustering = ClusteringPanel()
        self.clustering.runRequested.connect(lambda changes: self.set_params(**changes))
        self.clustering.stopRequested.connect(lambda: self.set_params(clustering=False))
        self.clustering.clusterToggled.connect(self.on_cluster_toggled)
        self.tabs = QTabWidget()
        self.tabs.addTab(self.geometry, "Geometric Spikes")
        self.tabs.addTab(self.clustering, "Clustering")

        center = QSplitter(Qt.Vertical)
        top = QWidget()
        top_lay = QVBoxLayout(top)
        top_lay.setContentsMargins(0, 0, 0, 0)
        top_lay.setSpacing(0)
        top_lay.addWidget(self.info)
        top_lay.addWidget(self.trace, 1)
        center.addWidget(top)
        center.addWidget(self.scope)
        center.setSizes([380, 320])
        split = QSplitter(Qt.Horizontal)
        split.addWidget(center)
        split.addWidget(self.tabs)
        split.setSizes([650, 450])
        lay = QHBoxLayout(body)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(self.panel)
        lay.addWidget(split, 1)
        self.resize(1400, 800)
        self.panel.load(self.params)
        self.clustering.load(self.params)

    # data from the block --------------------------------------------------------
    def on_data(self, result: dict):
        p = self.params
        self.panel.load(p)
        self.clustering.load(p)
        x = result.get("inputs", {}).get("in")
        outs = result.get("outputs", {})
        self.signal = x
        self.spikes = outs.get("spikes")
        clusters = outs.get("clusters")
        self.clusters = clusters if isinstance(clusters, ClusterData) else None
        if x is None or not x.channels:
            self.info.setText("Connect a continuous signal to the block's input.")
            return
        self.channel = resolve_channel(x, p.channel)
        self.panel.set_channels(list(x.channels), [x.channel_label(i) for i in range(x.n_channels)], self.channel)
        self.redraw()

    def on_channel(self, channel_id):
        """Another linked window selected a channel (legacy channelSelected)."""
        if self.signal is not None and channel_id in self.signal.channels:
            self.pick_channel(channel_id, broadcast=False)

    # user actions ---------------------------------------------------------------
    def pick_channel(self, channel_id, broadcast: bool = True):
        """Show a channel now; store it in the block parameters and tell linked windows."""
        if self.signal is None or channel_id not in self.signal.channels:
            return
        changed = channel_id != self.channel
        self.channel = channel_id
        self.panel.show_channel(channel_id)
        if changed:
            self.redraw()
        self.set_params(channel=str(channel_id))
        if broadcast:
            self.select_channel(channel_id)

    def on_threshold_drag_finished(self, which: str, value: float):
        """A threshold line was released: write it back to the block (detection recomputes live)."""
        self.set_params(**{which: round(float(value), 1)})

    def on_cluster_toggled(self, k: int, on: bool):
        """Legacy clusterToggled: overlay (or remove) the cluster's mean waveform on the spike scope."""
        c = self.clusters
        if on:
            if c is None or k in self.mean_items:
                return
            sel = c.mask(self.channel) & (c.labels == k)
            if sel.any():
                n_k = max(len(c.cluster_ids(self.channel)), 1)
                self.mean_items[k] = self.scope.add_mean(c.waveform_time(), c.waveforms[sel].mean(axis=0),
                                                         channel_color(k, n_k))
        else:
            item = self.mean_items.pop(k, None)
            if item is not None:
                self.scope.removeItem(item)

    # drawing --------------------------------------------------------------------
    def spikes_for(self, channel_id):
        """The channel's clusters when it was clustered (coloured by cluster), else the plain spikes."""
        c = self.clusters
        return c if c is not None and c.cluster_ids(channel_id) else self.spikes

    def grid_spikes(self):
        c = self.clusters
        return c if c is not None and c.clustering.get("channels") == "all" else self.spikes

    def checked_clusters(self) -> set[int]:
        """Ticked clusters of the shown channel (switching channel starts with none, like the legacy app)."""
        if self.clusters is None or self._table_channel != self.channel:
            return set()
        return self.clustering.checked()

    def redraw(self):
        x, ch, p = self.signal, self.channel, self.params
        if x is None or ch is None:
            return
        row = x.row_of(ch)
        if self._trace_key != (id(x), ch):
            self._trace_key = (id(x), ch)
            self.trace.set_trace(x.time(), x.data[row], row, x.n_channels)
            self.trace.set_bad_intervals(x.bad_intervals)
        self.trace.set_thresholds(p.mode, p.high, p.low)
        self._draw_spike_boxes()
        self._draw_scope()
        data = self.grid_spikes()
        if self._grid_key != id(data):
            self._grid_key = id(data)
            self.geometry.set_data(data, list(x.channels))
        self.geometry.set_current(ch)
        self._draw_clustering()
        self._update_info()

    def _draw_spike_boxes(self):
        ch = self.channel
        s = self.spikes_for(ch)
        if s is None:
            self.trace.set_spikes(np.zeros(0), np.zeros(0))
            return
        m = s.mask(ch)
        peaks = s.peak_times[m]
        labels = s.labels[m] if isinstance(s, ClusterData) else None
        self.trace.set_spikes(peaks - s.pre / s.fs, peaks + s.post / s.fs, labels)

    def _draw_scope(self):
        checked = self.checked_clusters()
        self.mean_items.clear()
        s = self.spikes_for(self.channel)
        if s is None:
            self.scope.plotItem.clear()
            self.scope.text.setText("")
            return
        self.scope.show_channel(s, self.channel, highlight=checked, title=f"Channel {self.channel}")
        for k in sorted(checked):
            self.on_cluster_toggled(k, True)

    def _draw_clustering(self):
        p, c, ch = self.params, self.clusters, self.channel
        checked = self.checked_clusters()
        self._table_channel = ch
        if not p.clustering:
            self.clustering.show_channel(None, ch, "Clustering is off — press Run Clustering.")
            return
        if c is None:
            self.clustering.show_channel(None, ch, "Clustering…")
            return
        n = int(c.mask(ch).sum())
        if not c.cluster_ids(ch):
            if ch in c.bad_channels:
                msg = f"Channel {ch} is marked bad — not clustered."
            elif c.clustering.get("channels") not in ("all", str(ch)):
                msg = "Clustering…"   # the shown channel changed; its clusters are being computed
            elif n < 2:
                msg = f"Channel {ch}: {n} spike{'s' if n != 1 else ''} — need at least 2 to cluster."
            else:
                msg = f"Channel {ch} is not clustered."
            self.clustering.show_channel(None, ch, msg)
            return
        algo = c.clustering.get("algorithm", "")
        self.clustering.show_channel(c, ch, f"Channel {ch}: {n} spikes, {len(c.cluster_ids(ch))} clusters ({algo})",
                                     checked=checked)

    def _update_info(self):
        x, s, ch = self.signal, self.spikes, self.channel
        parts = [f"Channel {x.channel_label(x.row_of(ch))}"]
        if ch in x.bad_channels:
            parts.append("marked bad (no detection)")
        if s is not None:
            n = int(s.mask(ch).sum())
            active = len(s.counts())
            parts.append(f"{n} spike{'s' if n != 1 else ''}")
            parts.append(f"{s.n_spikes} in total on {active} channel{'s' if active != 1 else ''}")
        if x.bad_intervals:
            parts.append(f"{len(x.bad_intervals)} artifact interval(s) skipped")
        self.info.setText("  ·  ".join(parts))
