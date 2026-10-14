"""Live window of the "Spike Viewer" block — the legacy "Spike analysis" tab (UItest.nSpikeAnalysisWidget).

Layout (like the legacy tab, with the detection panel of the legacy sidebar on the left):

    [detection panel] | single-channel trace (+ scrollbar, draggable thresholds, spike boxes) | tabs:
                      | spike scope (waveforms + mean + "Peak to peak")                        |  Geometric Spikes
                                                                                               |  Channels
                                                                                               |  Clustering

Everything shown comes from the block (inputs + "spikes"/"clusters" outputs, computed in the worker).
Edits (panel, threshold drag, Run Clustering, channel clicks) only change block parameters with
set_params(); the live controller recomputes and calls on_data() again.

On the trace: wheel / ← → page through time, Ctrl+wheel zooms, ↑ / ↓ show the previous / next channel.

Per channel: threshold edits go to the shown channel when "Own threshold" is ticked, else to the
threshold for all channels (nims/viewers/spike_settings.py). A newly connected saved sorting
("sorting" port) is loaded once into the parameters, so the panel shows its thresholds and clusters.
"""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMessageBox, QSplitter, QTabWidget, QVBoxLayout, QWidget

from nims.core.workers import POOL
from nims.data import ClusterData
from nims.viewers.spike_compute import warm_up
from nims.viewers.spike_settings import (ALL, FROM_FILE, MAD, SAVED, UV, channel_clustering, channel_detection,
                                         clustered_channels, default_detection, editable, editable_clustering,
                                         resolve_channel,
                                         saved_cluster_entry, saved_entry, settings_from_sorting, sorting_signature,
                                         thresholds_uv)

from ..scopes.plot_helpers import channel_color
from ..scopes.silhouette_jobs import SilhouetteJobs
from ..scopes.spike_plot import SpikePlot
from .base import ViewerWindow
from .registry import register_window
from .spike_viewer_channels import ChannelTable
from .spike_viewer_clustering import ClusteringPanel
from .spike_viewer_geometry import GeometryGrid
from .spike_viewer_panel import DetectionPanel
from .spike_viewer_trace import SpikeTrace


@register_window("Spike Viewer")
class SpikeViewerWindow(ViewerWindow):
    wants_inputs = True
    wants_outputs = True

    def build(self, body: QWidget):
        self.signal = None        # "in" (SignalData), None when only a sorting is connected
        self.sorting = None       # "sorting" input (saved Spikes / Clusters) or None
        self.ref = None           # signal, else sorting: channels / time base
        self.spikes = None        # "spikes" output
        self.clusters = None      # "clusters" output (None while clustering is off)
        self.channel = None       # shown channel id
        self._trace_key = None    # (signal id, channel) currently drawn in the trace
        self._grid_key = None     # id of the spike object drawn in the geometry grid
        self._table_channel = None  # channel whose cluster check boxes are shown
        self.mean_items: dict[int, object] = {}

        self.panel = DetectionPanel()
        self.panel.setFixedWidth(290)
        self.panel.changed.connect(lambda changes: self.set_params(**changes))
        self.panel.detectionEdited.connect(self.edit_detection)
        self.panel.ownToggled.connect(self.toggle_own_threshold)
        self.panel.applyAllRequested.connect(self.apply_threshold_to_all)
        self.panel.revertRequested.connect(self.revert_channel)
        self.panel.channelPicked.connect(self.pick_channel)
        self.panel.runPressed.connect(self.refresh)

        self.info = QLabel("")
        self.info.setStyleSheet("color:#37474f; padding:2px 4px;")
        self.trace = SpikeTrace()
        self.trace.thresholdMoved.connect(self.panel.show_threshold)
        self.trace.thresholdFinished.connect(self.on_threshold_drag_finished)
        self.trace.scroll_plot.nav.on_channel = self.step_channel   # ↑ / ↓ on the trace
        self.scope = SpikePlot()

        self.geometry = GeometryGrid()
        self.geometry.channelClicked.connect(self.pick_channel)
        self.channel_table = ChannelTable()
        self.channel_table.channelPicked.connect(self.pick_channel)
        self.channel_table.copyRequested.connect(self.copy_threshold_to)
        self.channel_table.resetRequested.connect(self.reset_thresholds)
        self.clustering = ClusteringPanel()
        self.clustering.runRequested.connect(self.run_clustering)
        self.clustering.clearRequested.connect(self.clear_clustering)
        self.clustering.silhouetteAllToggled.connect(lambda on: self.set_params(silhouette_all=bool(on)))
        self.clustering.stopRequested.connect(lambda: self.set_params(clustering=False))
        self.clustering.clusterToggled.connect(self.on_cluster_toggled)
        self.silhouettes = SilhouetteJobs(self)
        self.silhouettes.ready.connect(self._silhouette_ready)
        self.tabs = QTabWidget()
        self.tabs.addTab(self.geometry, "Geometric Spikes")
        self.tabs.addTab(self.channel_table, "Channels")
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
        if p.clustering:
            POOL.warm(warm_up)   # start the clustering workers early (no-op once running)
        ins = result.get("inputs", {})
        outs = result.get("outputs", {})
        x, s = ins.get("in"), ins.get("sorting")
        self.signal, self.sorting = x, s
        self.ref = x if x is not None else s
        self.spikes = outs.get("spikes")
        clusters = outs.get("clusters")
        self.clusters = clusters if isinstance(clusters, ClusterData) else None
        if s is not None and p.sorting_id != sorting_signature(s):
            # a newly connected sorting: load its thresholds / clusters into the block (one undo step);
            # the result shown now is already the sorting as saved
            self.set_params(**settings_from_sorting(p, s))
            self.status("Loaded the saved sorting: thresholds, spikes and clusters as saved")
        if self.ref is None or not self.ref.channels:
            self.info.setText("Connect a continuous signal (or a saved sorting) to the block's input.")
            return
        ref = self.ref
        self.channel = resolve_channel(ref, self.params.channel)
        self.panel.set_channels(list(ref.channels), [ref.channel_label(i) for i in range(ref.n_channels)],
                                self.channel)
        self.redraw()

    def on_channel(self, channel_id):
        """Another linked window selected a channel (legacy channelSelected)."""
        if self.ref is not None and channel_id in self.ref.channels:
            self.pick_channel(channel_id, broadcast=False)

    # user actions ---------------------------------------------------------------
    def pick_channel(self, channel_id, broadcast: bool = True):
        """Show a channel now; store it in the block parameters and tell linked windows."""
        if self.ref is None or channel_id not in self.ref.channels:
            return
        changed = channel_id != self.channel
        self.channel = channel_id
        self.panel.show_channel(channel_id)
        if changed:
            self.redraw()
        self.set_params(channel=str(channel_id))
        if broadcast:
            self.select_channel(channel_id)

    def step_channel(self, step: int):
        """Previous (-1) / next (+1) channel of the recording."""
        if self.ref is None or not self.ref.channels:
            return
        chans = list(self.ref.channels)
        i = chans.index(self.channel) if self.channel in chans else 0
        j = min(max(i + step, 0), len(chans) - 1)
        if j != i:
            self.pick_channel(chans[j])

    def sigma(self, ch) -> float:
        """Noise σ (µV) of a channel, from the last result (NaN while unknown)."""
        info = ((getattr(self.spikes, "detection", None) or {}).get("per_channel") or {}).get(str(ch)) or {}
        v = info.get("sigma")
        if v is None:
            v = channel_detection(self.params, ch).get("sigma")
        try:
            return float(v)
        except (TypeError, ValueError):
            return math.nan

    def edit_detection(self, changes: dict):
        """Threshold edits from the panel (values in the units shown): to the shown channel when it has
        its own threshold (a saved channel becomes its own), else to the threshold for all channels."""
        p, ch = self.params, self.channel
        if ch is None:
            return
        d = channel_detection(p, ch)
        e = editable(d)
        upd = {}
        for k, v in changes.items():
            if k in ("high", "low"):
                k = k if e["method"] == UV else f"{k}_sd"
            upd[k] = v
        if d["source"] == ALL:
            self.set_params(**upd)
            return
        e.update(upd)
        self.set_params(thresholds=dict(p.thresholds, **{str(ch): e}))

    def on_threshold_drag_finished(self, which: str, value: float):
        """A threshold line was released: write it back to the block (detection recomputes live)."""
        e = editable(channel_detection(self.params, self.channel))
        if e["method"] == MAD:
            s = self.sigma(self.channel)
            if not (math.isfinite(s) and s > 0):
                self.status("Noise σ of this channel is not known yet — try again in a moment.", error=True)
                return
            self.edit_detection({which: round(float(value) / s, 2)})
        else:
            self.edit_detection({which: round(float(value), 1)})

    def toggle_own_threshold(self, on: bool):
        """Own threshold on: the channel starts from the threshold for all channels. Off: back to it."""
        p, ch = self.params, str(self.channel)
        th = dict(p.thresholds)
        if on:
            th[ch] = editable(dict(default_detection(p), source=ALL))
        else:
            th.pop(ch, None)
        self.set_params(thresholds=th)

    def apply_threshold_to_all(self):
        """The shown channel's threshold becomes the one for all channels; own thresholds are cleared."""
        p = self.params
        e = editable(channel_detection(p, self.channel))
        others = [c for c in p.thresholds if c != str(self.channel)]
        if others:
            ask = QMessageBox.question(
                self, "Use for all channels",
                f"{len(others)} other channel(s) have their own threshold. Use this channel's threshold for "
                f"every channel?\n\n(Edit ▸ Undo brings them back.)")
            if ask != QMessageBox.Yes:
                return
        self.set_params(thresholds={}, **e)

    def copy_threshold_to(self, channels: list):
        """Give the selected channels the shown channel's threshold (as their own)."""
        p = self.params
        e = editable(channel_detection(p, self.channel))
        th = dict(p.thresholds)
        for ch in channels:
            th[str(ch)] = dict(e)
        self.set_params(thresholds=th)

    def reset_thresholds(self, channels: list):
        p = self.params
        self.set_params(thresholds={k: v for k, v in p.thresholds.items() if k not in {str(c) for c in channels}})

    def revert_channel(self):
        """The shown channel shows the connected sorting file again (spikes and clusters as saved)."""
        p, s, ch = self.params, self.sorting, self.channel
        if s is None or ch not in s.channels:
            return
        changes = {"thresholds": dict(p.thresholds, **{str(ch): saved_entry(s, ch)})}
        if isinstance(s, ClusterData) and s.cluster_ids(ch):
            changes["cluster_settings"] = dict(p.cluster_settings, **{str(ch): saved_cluster_entry(s, ch)})
            chans = list(p.cluster_channels)
            if not p.cluster_all and str(ch) not in chans:
                chans.append(str(ch))
            changes.update(clustering=True, cluster_channels=chans)
        self.set_params(**changes)

    def run_clustering(self, req: dict):
        """Run Clustering: the shown channel (kept with the ones clustered before) or every channel."""
        p, ch = self.params, str(self.channel)
        settings = {k: req[k] for k in ("algorithm", "n_clusters", "n_pcs")}
        cs = dict(p.cluster_settings)
        changes = dict(clustering=True, cluster_all=bool(req["all"]))
        if req["own"]:
            cs[ch] = settings
        else:
            cs.pop(ch, None)
            changes.update(settings)
        changes["cluster_settings"] = cs
        if not req["all"]:
            chans = [c for c in p.cluster_channels]
            if ch not in chans:
                chans.append(ch)
            changes["cluster_channels"] = chans
        self.set_params(**changes)

    def clear_clustering(self):
        p, ch = self.params, str(self.channel)
        chans = [c for c in p.cluster_channels if c != ch]
        if not chans and p.cluster_channels:
            self.set_params(clustering=False, cluster_channels=chans)
        else:
            self.set_params(cluster_channels=chans)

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

    def checked_clusters(self) -> set[int]:
        """Ticked clusters of the shown channel (switching channel starts with none, like the legacy app)."""
        if self.clusters is None or self._table_channel != self.channel:
            return set()
        return self.clustering.checked()

    def redraw(self):
        ref, ch, p = self.ref, self.channel, self.params
        if ref is None or ch is None:
            return
        x = self.signal
        d = channel_detection(p, ch)
        can_edit = x is not None
        can_revert = (self.sorting is not None and ch in self.sorting.channels and d["source"] != FROM_FILE
                      and can_edit)
        self.panel.load(p, d, self.sigma(ch), can_revert=can_revert, can_edit=can_edit)
        # clustering works on the spikes, so it stays editable with only a saved sorting connected
        self.clustering.load(p, channel_clustering(p, ch),
                             self.clusters is not None and bool(self.clusters.cluster_ids(ch)))
        if x is not None:
            row = x.row_of(ch)
            if self._trace_key != (id(x), ch):
                self._trace_key = (id(x), ch)
                self.trace.set_trace(x.time(), x.data[row], row, x.n_channels)
                self.trace.set_bad_intervals(x.bad_intervals)
        elif self._trace_key != (id(ref), None):
            # only a saved sorting: an empty time line with the spike boxes
            self._trace_key = (id(ref), None)
            t = ref.peak_times if ref.n_spikes else np.zeros(1) + ref.t0
            self.trace.set_trace(np.array([float(ref.t0), float(t.max()) + ref.post / ref.fs]), np.zeros(2))
            self.trace.set_bad_intervals(ref.bad_intervals)
        e = editable(d)
        hi, lo = thresholds_uv(d if d["method"] == SAVED else e, self.sigma(ch))
        self.trace.set_thresholds(e["mode"], hi, lo)
        self._draw_spike_boxes()
        self._draw_scope()
        data = self.clusters if self.clusters is not None else self.spikes
        if self._grid_key != id(data):
            self._grid_key = id(data)
            self.geometry.set_data(data, list(ref.channels))
        self.geometry.set_current(ch)
        self.channel_table.update_table(list(ref.channels), [ref.channel_label(i) for i in range(ref.n_channels)],
                                        p, self.spikes, self.clusters, ch)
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
            done = str(c.clustering.get("channels", ""))
            done = {t.strip() for t in done.split(",")} if done != "all" else {str(k) for k in c.channels}
            wanted = ch in clustered_channels(p, list(self.ref.channels), ch)
            if ch in c.bad_channels:
                msg = f"Channel {ch} is marked bad — not clustered."
            elif not wanted:
                msg = f"Channel {ch} is not clustered — press Run Clustering."
            elif str(ch) not in done:
                msg = "Clustering…"   # just asked for; its clusters are being computed
            elif n < 2:
                msg = f"Channel {ch}: {n} spike{'s' if n != 1 else ''} — need at least 2 to cluster."
            else:
                msg = f"Channel {ch} is not clustered."
            self.clustering.show_channel(None, ch, msg)
            return
        per = (c.clustering.get("per_channel") or {}).get(str(ch)) or {}
        algo = per.get("algorithm") or editable_clustering(channel_clustering(p, ch))["algorithm"]
        self.clustering.show_channel(c, ch, f"Channel {ch}: {n} spikes, {len(c.cluster_ids(ch))} clusters ({algo})",
                                     checked=checked)
        values = self.silhouettes.request(c, ch)   # computed now if needed (None: on a background thread)
        if values is not None:
            self.clustering.set_silhouette(values)

    def _silhouette_ready(self, clusters, ch, values: dict):
        if clusters is self.clusters and ch == self.channel:
            self.clustering.set_silhouette(values)

    def _update_info(self):
        ref, s, ch = self.ref, self.spikes, self.channel
        parts = [f"Channel {ref.channel_label(ref.row_of(ch))}"]
        if self.signal is None:
            parts.append("saved sorting only (connect the recording to 'in' to edit)")
        if ch in ref.bad_channels:
            parts.append("marked bad (no detection)")
        if s is not None:
            n = int(s.mask(ch).sum())
            active = len(s.counts())
            parts.append(f"{n} spike{'s' if n != 1 else ''}")
            parts.append(f"{s.n_spikes} in total on {active} channel{'s' if active != 1 else ''}")
        if ref.bad_intervals:
            parts.append(f"{len(ref.bad_intervals)} artifact interval(s) skipped")
        self.info.setText("  ·  ".join(parts))
