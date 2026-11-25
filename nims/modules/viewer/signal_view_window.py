"""Window of the Signal view block: all channels (or one in detail) and the probe surface.

  Channels     stacked traces with a µV scale in every row, spacing (+/-), scrollbars, clickable channel bands,
               spike marks, bad intervals / bad channels; double-click a channel to see it alone, large, with a
               µV axis (double-click again to go back) (nims/modlib/internal/windows/signal_viewer_traces.py)
  Spatial 3D   probe surface over time (nims/modlib/internal/plots/spatial_3d.py; needs PyOpenGL)

The legacy "Idv Channels" tab (one plot per channel) is replaced by the single-channel view.
The Signal view is the view block for signals: it also opens as a temporary View on any block that gives a
signal (right-click → View ▸ Signal view); the followed output is then its "in" input and there are no
spike marks (no "spikes" input).
Clicking a channel band selects it here and in every linked window (Spectral analysis, spike sorting ...).
When the pipeline upstream changes, the new data replaces the curves in place: zoom, scroll, spacing, the open
tab and the selected channel are kept. The 3D tab is (re)built lazily, only while it is visible (legacy
ensureSpatialSignalWidget).
"""
from __future__ import annotations

from PySide6.QtWidgets import QLabel, QTabWidget, QVBoxLayout, QWidget

from nims.api import has_lazy
from nims.api.gui import ViewerWindow, register_window
from nims.modlib.internal.windows.signal_viewer_traces import StackedTraces
from nims.modules.viewer.signal_view import BLOCK_NAME

TAB_ALL, TAB_3D = 0, 1


@register_window(BLOCK_NAME)
class SignalViewerWindow(ViewerWindow):
    wants_inputs = True
    wants_outputs = False   # the output is the input itself
    temporary_ok = True     # View ▸ Signal view on any signal output
    view_order = 10         # first in the View ▸ menu of a signal
    accepts_lazy = True     # a recording still in its file: the traces read only around the view

    def build(self, body: QWidget):
        self.data = None
        self.spikes = None
        self._dirty_3d = False
        self.traces = StackedTraces()
        self.traces.channelClicked.connect(self._row_clicked)
        self.spatial_host = QWidget()
        self._spatial_lay = QVBoxLayout(self.spatial_host)
        self._spatial_lay.setContentsMargins(0, 0, 0, 0)
        self.spatial = QLabel("Open this tab to build the 3D view.")
        self._spatial_lay.addWidget(self.spatial)
        self.tabs = QTabWidget()
        self.tabs.addTab(self.traces, "Channels")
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
        self._dirty_3d = True
        self._tab_changed(self.tabs.currentIndex())

    def _tab_changed(self, index: int):
        if self.data is not None and index == TAB_3D and self._dirty_3d:
            self._dirty_3d = False
            self._build_spatial()

    def _build_spatial(self):
        from nims.modlib.internal.plots.spatial_3d import open_spatial_3d
        old = self.spatial
        frame = getattr(getattr(old, "scroll", None), "value", lambda: 0)()
        try:
            if has_lazy(self.data):   # it would read the whole recording
                raise ValueError("the recording is still in its file (too large to read whole). Make it smaller "
                                 "first: fewer channels (Channel editor), a shorter part (Time editor) or Downsample.")
            w = open_spatial_3d(self.data, self.spatial_host)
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
        self.select_channel(self.data.channels[row])

    def on_channel(self, channel_id):
        if self.data is None or channel_id not in self.data.channels:
            return
        row = list(self.data.channels).index(channel_id)
        self.traces.set_selected(row)
        if self.traces.single_row is not None:     # the single view follows the linked channel
            self.traces.set_single(row)
