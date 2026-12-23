"""A long-signal curve that costs nothing while hidden, and is drawn coarser while the view moves.

pyqtgraph re-clips and re-downsamples every curve on each pan / zoom, hidden or not, and setData() scans the
whole array for its bounds. Stacked-channel views (Signal view, Spike Detection) switch between all channels
and one channel; LazyCurve keeps its data (a view of the signal, no copy) and simply skips the work while it
is hidden, then catches up with one update for the current view when it is shown again — so going back to all
channels is a visibility switch instead of refilling every curve.

While the view moves (scroll, wheel, zoom) the curves are drawn with fewer points: peak downsampling keeps
two min/max pairs per pixel instead of five (MOVING_FACTOR vs RESTING_FACTOR), so fast scrolling keeps up
instead of showing blank frames. The peaks stay, so the traces look almost the same (with one pair per pixel a
spike whose peak straddles two blocks is drawn a pixel wider). REFINE_MS after the last move all curves of the
view are drawn again at full detail. The downsampling itself is pyqtgraph's own (only its public
autoDownsampleFactor option changes).
"""
from __future__ import annotations

import weakref

import pyqtgraph as pg
from PySide6.QtCore import QTimer

RESTING_FACTOR = 5.0    # peak-downsampled blocks per pixel at rest (pyqtgraph's default)
MOVING_FACTOR = 2.0     # while the view moves: two min/max pairs per pixel (one pair per pixel widens spikes
                        # by a pixel where a peak straddles two blocks)
REFINE_MS = 150


class LazyCurve(pg.PlotDataItem):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._behind = False
        self.setDownsampling(auto=True, method="peak")
        self.setClipToView(True)
        self.opts["autoDownsampleFactor"] = RESTING_FACTOR
        self.setVisible(False)

    def viewRangeChanged(self, vb=None, ranges=None, changed=None):
        if not self.isVisible():
            self._behind = True       # update when shown again
            return
        if changed is None or changed[0]:
            self.opts["autoDownsampleFactor"] = MOVING_FACTOR
            _refine_later(self.getViewBox(), self)
        super().viewRangeChanged(vb, ranges, changed)

    def refine(self):
        """Draw again at full detail (after the view stopped moving)."""
        if self.opts["autoDownsampleFactor"] == RESTING_FACTOR:
            return
        self.opts["autoDownsampleFactor"] = RESTING_FACTOR
        if self.isVisible():
            pg.PlotDataItem.viewRangeChanged(self)   # pyqtgraph's own "view changed": downsample again
        else:
            self._behind = True

    def show_curve(self):
        if not self.isVisible():
            self.setVisible(True)
            if self._behind:
                self._behind = False
                self.updateItems(styleUpdate=False)

    def hide_curve(self):
        self.setVisible(False)


def _refine_later(vb, curve: LazyCurve):
    """Remember `curve` and (re)start the view's one-shot timer that draws the moved curves at full detail
    when moving stops."""
    if vb is None:
        return
    moved = getattr(vb, "_nims_moved_curves", None)
    if moved is None:
        moved = vb._nims_moved_curves = weakref.WeakSet()
        timer = vb._nims_refine_timer = QTimer()
        timer.setSingleShot(True)
        timer.setInterval(REFINE_MS)
        timer.timeout.connect(lambda vb=weakref.ref(vb): vb() is not None and _refine(vb()))
    moved.add(curve)
    vb._nims_refine_timer.start()


def _refine(vb):
    moved = getattr(vb, "_nims_moved_curves", None)
    for curve in list(moved or ()):
        try:
            curve.refine()
        except RuntimeError:   # the window closed before the timer fired (Qt object already deleted)
            pass
    if moved is not None:
        moved.clear()
