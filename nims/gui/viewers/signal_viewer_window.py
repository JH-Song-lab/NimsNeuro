"""Window of the Signal Viewer block: legacy "All Channels", "Idv Channels" and "Spatial Signal" tabs.

  All Channels   stacked traces, spacing (+/-), scrollbars, clickable channel bands, spike boxes,
                 bad intervals / bad channels (nims/gui/viewers/signal_viewer_traces.py)
  Idv Channels   one resizable plot per channel, linked time axes (signal_viewer_channels.py)
  Spatial 3D     probe surface over time (reuses the Spatial 3D scope; needs PyOpenGL)

Clicking a channel band selects it here and in every linked window (Spectral Viewer, spike sorting ...).
When the pipeline upstream changes, the new data replaces the curves in place: zoom, scroll,
spacing, plot heights, the open tab and the selected channel are kept. The Idv / 3D tabs are
(re)built lazily, only while they are visible (legacy ensureSpatialSignalWidget).
"""
from __future__ import annotations

from PySide6.QtWidgets import QLabel, QTabWidget, QVBoxLayout, QWidget

from nims.viewers.signal_viewer import BLOCK_NAME

from .base import ViewerWindow
from .registry import register_window
from .signal_viewer_channels import IdvChannels
from .signal_viewer_traces import StackedTraces

TAB_ALL, TAB_IDV, TAB_3D = 0, 1, 2


@register_window(BLOCK_NAME)
class SignalViewerWindow(ViewerWindow):
    wants_inputs = True
    wants_outputs = False   # the output is the input itself

    def build(self, body: QWidget):
        self.data = None
        self.spikes = None
        self._dirty = {TAB_IDV: False, TAB_3D: False}
        self.traces = StackedTraces()
        self.traces.channelClicked.connect(self._row_clicked)
        self.idv = IdvChannels()
        self.spatial_host = QWidget()
        self._spatial_lay = QVBoxLayout(self.spatial_host)
        self._spatial_lay.setContentsMargins(0, 0, 0, 0)
        self.spatial = QLabel("Open this tab to build the 3D view.")
        self._spatial_lay.addWidget(self.spatial)
        self.tabs = QTabWidget()
        self.tabs.addTab(self.traces, "All Channels")
        self.tabs.addTab(self.idv, "Idv Channels")
        self.tabs.addTab(self.spatial_host, "Spatial 3D")
        self.tabs.currentChanged.connect(self._tab_changed)
        lay = QVBoxLayout(body)
        lay.setContentsMargins(4, 0, 4, 4)
        lay.addWidget(self.tabs)

    # data ----------------------------------------------------------------------------
    def on_data(self, result: dict):
        ins = result.get("inputs", {})
        x = ins.get("in")
        if x is None:
            self.status("connect a signal to the 'in' port", error=True)
            return
        self.data, self.spikes = x, ins.get("spikes")
        self.traces.set_data(x, self.spikes)
        self._dirty = {TAB_IDV: True, TAB_3D: True}
        self._tab_changed(self.tabs.currentIndex())

    def _tab_changed(self, index: int):
        if self.data is None or not self._dirty.get(index):
            return
        self._dirty[index] = False
        if index == TAB_IDV:
            self.idv.set_data(self.data)
        elif index == TAB_3D:
            self._build_spatial()

    def _build_spatial(self):
        from ..scopes.spatial_3d import open_spatial_3d
        old = self.spatial
        frame = getattr(getattr(old, "scroll", None), "value", lambda: 0)()
        try:
            w = open_spatial_3d(self.data, self.node.title, self.spatial_host)
        except Exception as e:  # e.g. no OpenGL context
            w = QLabel(f"3D view unavailable: {type(e).__name__}: {e}")
            w.setMargin(20)
        self._spatial_lay.replaceWidget(old, w)
        old.hide()
        old.deleteLater()
        self.spatial = w
        scroll = getattr(w, "scroll", None)
        if scroll is not None and frame:
            scroll.setValue(min(frame, scroll.maximum()))

    # channel link -------------------------------------------------------------------------
    def _row_clicked(self, row: int):
        self.idv.show_row(row, scroll=self.tabs.currentIndex() == TAB_IDV)
        self.select_channel(self.data.channels[row])

    def on_channel(self, channel_id):
        if self.data is None or channel_id not in self.data.channels:
            return
        row = list(self.data.channels).index(channel_id)
        self.traces.set_selected(row)
        self.idv.show_row(row, scroll=self.tabs.currentIndex() == TAB_IDV)
