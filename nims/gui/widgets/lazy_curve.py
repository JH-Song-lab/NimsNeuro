"""A long-signal curve that costs nothing while hidden.

pyqtgraph re-clips and re-downsamples every curve on each pan / zoom, hidden or not, and setData() scans the
whole array for its bounds. Stacked-channel views (Signal Viewer, Spike Detection) switch between all channels
and one channel; LazyCurve keeps its data (a view of the signal, no copy) and simply skips the work while it
is hidden, then catches up with one update for the current view when it is shown again — so going back to all
channels is a visibility switch instead of refilling every curve.
"""
from __future__ import annotations

import pyqtgraph as pg


class LazyCurve(pg.PlotDataItem):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._behind = False
        self.setDownsampling(auto=True, method="peak")
        self.setClipToView(True)
        self.setVisible(False)

    def viewRangeChanged(self, *args, **kwargs):
        if not self.isVisible():
            self._behind = True       # update when shown again
            return
        super().viewRangeChanged(*args, **kwargs)

    def show_curve(self):
        if not self.isVisible():
            self.setVisible(True)
            if self._behind:
                self._behind = False
                self.updateItems(styleUpdate=False)

    def hide_curve(self):
        self.setVisible(False)
