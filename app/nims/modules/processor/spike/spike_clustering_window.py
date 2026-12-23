"""Live window of the "Spike Clustering" block (spike sorting step 2).

    [ Channel ] [ Probe map ]
    Channel:   one panel of waveforms per cluster of the current channel  │ settings · PCA scatter · quality
    Probe map: every channel's cluster average ± SEM laid out like the probe (click = current channel,
               double click = open it in the Channel tab)

Probe map (spike_clustering_overview.py): compare the clusters of many channels at once; mean or median ± SEM;
the size of its plots (px, or fit the window) is kept in the block.
Channel, left (spike_clustering_waveforms.py): each cluster's own waveforms (thinner / fainter when many).
Channel, right (spike_clustering_panel.py): algorithm / clusters / PCs for all channels or this channel
(applied with Run Clustering), the PC1 / PC2 scatter and the quality table; ticking a cluster highlights it
in the scatter and its waveform panel. Silhouettes of the current channel are computed in the background.
Lines & colours… (spike_clustering_style.py): cluster colours, line widths / opacity and the PCA point size of
all three parts, kept in the block as view settings.
"""
from __future__ import annotations

import dataclasses

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QHBoxLayout, QLabel, QPushButton, QSplitter, QTabWidget, QVBoxLayout,
                               QWidget)

from nims.api import ClusterData
from nims.api.gui import NothingToShow, ViewerWindow, register_window
from nims.modlib.internal.plots.silhouette_jobs import SilhouetteJobs
from nims.modlib.internal.spike.spike_settings import (channel_clustering, clustered_channels,
                                                       editable_clustering, resolve_channel, sorting_signature)
from nims.modlib.internal.windows.spike_clustering_overview import MeansOverview
from nims.modlib.internal.windows.spike_clustering_panel import ClusteringPanel
from nims.modlib.internal.windows.spike_clustering_style import ClusterStyle, LinesColoursDialog, cluster_numbers
from nims.modlib.internal.windows.spike_clustering_waveforms import ClusterWaveforms
from nims.modules.processor.spike.spike_clustering import BLOCK_NAME, MEAN, MEDIAN, from_sorting


CHANNEL_TAB, MAP_TAB = "Channel", "Probe map"


@register_window(BLOCK_NAME)
class SpikeClusteringWindow(ViewerWindow):
    shows_plot = True
    wants_inputs = True
    wants_outputs = True

    def build(self, body: QWidget):
        self.spikes = None       # input
        self.clusters = None     # output
        self.channel = None

        self.overview = MeansOverview([MEAN, MEDIAN])
        self.overview.channelClicked.connect(self.pick_channel)
        self.overview.channelOpened.connect(self.open_channel)
        self.overview.statChanged.connect(self._stat_changed)
        self.overview.set_plot_size(self.params.map_width, self.params.map_height)
        self.overview.sizeChanged.connect(lambda w, h: self.set_params(map_width=w, map_height=h))

        self.channel_box = QComboBox()
        self.channel_box.currentIndexChanged.connect(self._channel_box_changed)
        prev_b, next_b = QPushButton("◀"), QPushButton("▶")
        for b, step in ((prev_b, -1), (next_b, 1)):
            b.setFixedWidth(30)
            b.clicked.connect(lambda _=False, s=step: self.step_channel(s))
        self.detail_info = QLabel("")
        self.detail_info.setStyleSheet("color:#37474f;")
        self.style_dialog = None
        self.style_button = QPushButton("Lines && colours…")
        self.style_button.setToolTip("Cluster colours, line widths and opacity, PCA point size")
        self.style_button.clicked.connect(self.open_style)
        head = QHBoxLayout()
        head.addWidget(QLabel("<b>Channel</b>"))
        head.addWidget(prev_b)
        head.addWidget(self.channel_box)
        head.addWidget(next_b)
        head.addWidget(self.detail_info, 1)
        head.addWidget(self.style_button)
        self.waves = ClusterWaveforms()
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.addLayout(head)
        ll.addWidget(self.waves, 1)

        self.panel = ClusteringPanel()
        self.panel.runRequested.connect(self.run_clustering)
        self.panel.clearRequested.connect(self.clear_clustering)
        self.panel.silhouetteAllToggled.connect(lambda on: self.set_params(silhouette_all=bool(on)))
        self.panel.clusterToggled.connect(lambda k, on: self.waves.highlight(k, on))
        self.panel.setMinimumWidth(330)
        self.silhouettes = SilhouetteJobs(self)
        self.silhouettes.ready.connect(self._silhouette_ready)

        bottom = QSplitter(Qt.Horizontal)
        bottom.addWidget(left)
        bottom.addWidget(self.panel)
        bottom.setSizes([900, 380])
        self.tabs = QTabWidget()
        self.tabs.addTab(bottom, CHANNEL_TAB)
        self.tabs.addTab(self.overview, MAP_TAB)
        self.tabs.setTabToolTip(1, "Every channel's cluster averages laid out like the probe "
                                   "(click: current channel, double click: open it)")
        self.tabs.setCurrentIndex(1 if self.params.tab == MAP_TAB else 0)
        self.tabs.currentChanged.connect(lambda i: self.set_params(tab=self.tabs.tabText(i)))
        lay = QVBoxLayout(body)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(self.tabs)
        self.resize(1400, 900)
        self.panel.load(self.params)

    # data -------------------------------------------------------------------------------------------
    def on_data(self, result: dict):
        p = self.params
        s = result.get("inputs", {}).get("spikes")
        c = result.get("outputs", {}).get("clusters")
        self.spikes = s
        self.clusters = c if isinstance(c, ClusterData) else None
        if isinstance(s, ClusterData) and p.sorting_id != sorting_signature(s):
            self.set_params(**from_sorting(p, s))
            self.status("Loaded the saved clusters: shown as saved until a channel is clustered again")
        ref = self._ref()
        if ref is None or not ref.channels:
            self.detail_info.setText("Connect spikes (Spike Detection) to the block's input.")
            return
        self.tabs.setVisible(ref.has_waveforms)    # nothing old stays on screen, no Run Clustering to press
        if not ref.has_waveforms:
            raise NothingToShow("These spikes have no waveforms (spike times only, e.g. units read from a file): "
                                "this window shows and sorts spike shapes. Spike Curation still edits and labels "
                                "the units.")
        self.channel = resolve_channel(ref, self.params.channel)
        self._fill_channel_box(ref)
        self.redraw()

    def on_channel(self, channel_id):
        ref = self._ref()
        if ref is not None and channel_id in ref.channels:
            self.pick_channel(channel_id, broadcast=False)

    def _ref(self):
        """The clusters when there are some, else the input spikes."""
        return self.clusters if self.clusters is not None else self.spikes

    def _labels(self, ref) -> dict:
        return {c: ref.channel_label(i) for i, c in enumerate(ref.channels)}

    def _fill_channel_box(self, ref):
        ids = list(ref.channels)
        if getattr(self, "_box_ids", None) != ids:
            self._box_ids = ids
            self.channel_box.blockSignals(True)
            self.channel_box.clear()
            self.channel_box.addItems([ref.channel_label(i) for i in range(ref.n_channels)])
            self.channel_box.blockSignals(False)
        if self.channel in ids:
            self.channel_box.blockSignals(True)
            self.channel_box.setCurrentIndex(ids.index(self.channel))
            self.channel_box.blockSignals(False)

    # channel -----------------------------------------------------------------------------------------
    def _channel_box_changed(self, i):
        ids = getattr(self, "_box_ids", [])
        if 0 <= i < len(ids):
            self.pick_channel(ids[i])

    def pick_channel(self, channel_id, broadcast: bool = True):
        ref = self._ref()
        if ref is None or channel_id not in ref.channels:
            return
        if channel_id != self.channel:
            self.channel = channel_id
            self.set_params(channel=str(channel_id))
            self._fill_channel_box(ref)
            self.overview.set_current(channel_id)
            self._draw_detail()
        if broadcast:
            self.select_channel(channel_id)

    def open_channel(self, channel_id):
        """Probe map double click: that channel in the Channel tab."""
        self.pick_channel(channel_id)
        self.tabs.setCurrentIndex(0)

    def step_channel(self, step: int):
        ids = getattr(self, "_box_ids", [])
        if ids:
            i = ids.index(self.channel) if self.channel in ids else 0
            self.pick_channel(ids[min(max(i + step, 0), len(ids) - 1)])

    def _stat_changed(self, text: str):
        self.set_params(stat=text)
        self._draw_detail()

    def typed_params(self):
        """With the settings chosen in the panel but not run yet (unless they are the channel's own)."""
        return dataclasses.replace(self.params, **self.panel.settings()) if not self.panel.own.isChecked() \
            else self.params

    def show_params(self):
        self.panel.forget_edits()
        self.panel.load(self.params)
        self.overview.set_plot_size(self.params.map_width, self.params.map_height)
        super().show_params()            # the shown channel's own settings, lines and colours

    # clustering settings ----------------------------------------------------------------------------
    def run_clustering(self, req: dict):
        """Run Clustering: settings for all channels, or this channel's own; every channel or this one too."""
        p, ch = self.params, str(self.channel)
        settings = {k: req[k] for k in ("algorithm", "n_clusters", "n_pcs")}
        cs = dict(p.cluster_settings)
        changes = dict(cluster_all=bool(req["all"]))
        if req["own"]:
            cs[ch] = settings
        else:
            cs.pop(ch, None)
            changes.update(settings)
        changes["cluster_settings"] = cs
        if not req["all"]:
            chans = list(p.cluster_channels)
            if ch not in chans:
                chans.append(ch)
            changes["cluster_channels"] = chans
        self.set_params(**changes)

    def clear_clustering(self):
        p, ch = self.params, str(self.channel)
        self.set_params(cluster_channels=[c for c in p.cluster_channels if c != ch])

    # lines & colours ----------------------------------------------------------------------------------
    def cluster_style(self) -> ClusterStyle:
        return ClusterStyle.of(self.params, self._ref())

    def open_style(self):
        if self.style_dialog is None:
            self.style_dialog = LinesColoursDialog(self)
            self.style_dialog.changed.connect(self.set_style)
        self._load_style()
        self.style_dialog.show()
        self.style_dialog.raise_()
        return self.style_dialog

    def set_style(self, changes: dict | None = None, **more):
        """Change lines & colours (view settings of the block): colors={"0": "#d03535"}, wave_width=1.0, …"""
        changes = dict(changes or {}, **more)
        self.set_params(**changes)
        self.redraw()

    def _load_style(self):
        if self.style_dialog is not None:
            self.style_dialog.load(self.cluster_style(), cluster_numbers(self._ref()))

    # drawing ------------------------------------------------------------------------------------------
    def redraw(self):
        ref = self._ref()
        if ref is None or self.channel is None:
            return
        self.overview.set_data(ref, list(ref.channels), self._labels(ref), self.params.stat, self.cluster_style())
        self.overview.set_current(self.channel)
        self._draw_detail()
        self._load_style()

    def _message(self) -> str:
        p, c, ch = self.params, self.clusters, self.channel
        if c is None:
            return "Clustering…"
        if c.cluster_ids(ch):
            return ""
        n = int(c.mask(ch).sum())
        done = str(c.clustering.get("channels", ""))
        done = {t.strip() for t in done.split(",")} if done != "all" else {str(k) for k in c.channels}
        if ch in c.bad_channels:
            return f"Channel {ch} is marked bad — not clustered."
        if ch not in clustered_channels(p, list(c.channels)):
            return f"Channel {ch} is not clustered — press Run Clustering."
        if str(ch) not in done:
            return "Clustering…"
        if n < 2:
            return f"Channel {ch}: {n} spike{'s' if n != 1 else ''} — need at least 2 to cluster."
        return f"Channel {ch} is not clustered."

    def _draw_detail(self):
        p, c, ch = self.params, self.clusters, self.channel
        data = c if c is not None else self.spikes
        clustered = c is not None and bool(c.cluster_ids(ch))
        self.panel.load(p, channel_clustering(p, ch), clustered, can_edit=self.spikes is not None)
        checked = self.panel.checked() if getattr(self, "_detail_channel", None) == ch else set()
        self._detail_channel = ch
        msg = self._message()
        stat = "median" if p.stat == MEDIAN else "mean"
        style = self.cluster_style()
        self.waves.show_channel(data, ch, stat, highlight=checked, message=msg, style=style)
        if clustered:
            per = (c.clustering.get("per_channel") or {}).get(str(ch)) or {}
            algo = per.get("algorithm") or editable_clustering(channel_clustering(p, ch))["algorithm"]
            n = int(c.mask(ch).sum())
            self.detail_info.setText(f"{n} spikes · {len(c.cluster_ids(ch))} clusters ({algo})")
            self.panel.show_channel(c, ch, "", checked=checked, style=style)
            values = self.silhouettes.request(c, ch)
            if values is not None:
                self.panel.set_silhouette(values)
        else:
            n = int(data.mask(ch).sum()) if data is not None else 0
            self.detail_info.setText(f"{n} spikes")
            self.panel.show_channel(None, ch, msg)

    def _silhouette_ready(self, clusters, ch, values: dict):
        if clusters is self.clusters and ch == self.channel:
            self.panel.set_silhouette(values)
