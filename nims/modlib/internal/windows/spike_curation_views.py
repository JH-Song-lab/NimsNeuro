"""Spike Curation part: the current channel's chosen units as waveforms and as PCA points, for picking spikes.

WaveformView  the units' waveforms in their colours (the more lines the thinner / fainter) with the average;
              click a waveform to pick it, or draw a cut line across waveforms (✂ button or Ctrl+drag) to pick
              every spike that crosses it. Shift adds to the picked spikes. The Lines row above the plot
              (nims/modlib/internal/plots/line_controls.py) sets the opacity / width / number of the waveform lines while looking.
FeatureView   PC1 / PC2 of the same spikes; click a point, or draw a polygon (⬠ button: click the corners,
              double click or click the first corner to close; right click or Esc drops it).
Both pick among every spike of the shown units (not only the drawn subset) and show the picked spikes in
black; a click on nothing (no waveform within CLICK_PX, no PCA point within POINT_PX) clears them (with Shift:
keeps them). Other units of the channel can be shown in grey for comparison. Unit colours: the default palette
or the user's own (`colors` = {"3": "#rrggbb"}, set in the unit table; unit_color()).
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from nims.api.gui import channel_color, plot_theme
from nims.modlib.internal.plots.line_controls import LineControls
from nims.modlib.internal.plots.plot_helpers import snippets_path
from nims.modlib.internal.spike.selection import crossing_line, inside_polygon, nearest_waveform
from nims.modlib.internal.windows.spike_curation_select import SelectPlot

MAX_PICKED_DRAWN = 600
CLICK_PX = 6             # a click this close (vertically) to a waveform picks it
POINT_PX = 14            # a click this close to a PCA point picks it
GREY = (144, 164, 174)


def unit_color(k: int, n_colors: int, alpha: int = 255, colors: dict | None = None):
    """Unit k's colour: the user's own (colors = {"3": "#rrggbb"}, the same on every channel) or the palette."""
    own = (colors or {}).get(str(k)) if k >= 0 else None
    if own:
        c = pg.mkColor(own)
        c.setAlpha(alpha)
        return c
    return pg.mkColor(GREY) if k < 0 else channel_color(k, max(n_colors, 1), alpha)


def channel_units(c, ch):
    idx = np.flatnonzero(c.spike_channel == ch)
    lab = c.labels[idx]
    return idx, lab, max(int(lab.max()) + 1, 1) if len(lab) else 1


class _PickView(QWidget):
    spikesPicked = Signal(object, bool)   # global spike indices (np.ndarray), additive

    def __init__(self, gesture: str, button_text: str, tip: str, parent=None):
        super().__init__(parent)
        self.plot = SelectPlot(gesture)
        self.plot.setAntialiasing(True)
        self.plot.selected.connect(self._gesture)
        self.plot.clicked.connect(self._click)
        self.mode = QPushButton(button_text)
        self.mode.setCheckable(True)
        self.mode.setToolTip(tip)
        self.mode.toggled.connect(lambda on: setattr(self.plot, "select_mode", on))
        self.others = QCheckBox("Other units in grey")
        self.others.toggled.connect(lambda _: self.redraw())
        self.info = QLabel("")
        self.info.setStyleSheet("color:#607d8b;")
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.mode)
        row.addWidget(self.others)
        row.addWidget(self.info, 1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(row)
        lay.addWidget(self.plot, 1)
        self.c = None
        self.ch = None
        self.units: list[int] = []
        self.picked = np.zeros(0, np.int64)
        self.pool = np.zeros(0, np.int64)     # spikes that can be picked (the shown units)
        self.colors: dict = {}                # the user's unit colours

    def show_units(self, c, ch, units: list[int], picked: np.ndarray):
        self.c, self.ch, self.units, self.picked = c, ch, list(units), np.asarray(picked, np.int64)
        self.plot.setLabel("left", f"Amplitude ({c.unit_of(ch) if c is not None else 'µV'})")
        self.redraw()

    def _gesture(self, kind, p0, p1, additive):
        pass

    def _click(self, x, y, additive):
        pass


class WaveformView(_PickView):
    def __init__(self, parent=None):
        super().__init__("line", "✂ Cut line", "Draw a line across waveforms to pick every spike it crosses "
                                               "(or hold Ctrl and drag). Shift adds.", parent)
        self.plot.setLabel("bottom", "Time (ms)")
        self.plot.setLabel("left", "Amplitude (µV)")
        self.lines = LineControls()
        self.lines.previewed.connect(self.redraw)
        self.layout().insertWidget(1, self.lines)

    def redraw(self):
        p = self.plot
        p.plotItem.clear()
        c, ch = self.c, self.ch
        if c is None or ch is None:
            return
        idx, lab, n_colors = channel_units(c, ch)
        if not c.has_waveforms:   # spike times only (e.g. units read from a file): nothing to draw, still pickable
            shown = set(self.units) if self.units else set(lab.tolist())
            self.pool = idx[np.isin(lab, sorted(shown))] if len(idx) else np.zeros(0, np.int64)
            self.info.setText("no waveforms (spike times only): pick spikes in the trace above, or Pick all")
            return
        t = c.waveform_time() * 1000
        self._t = t
        rng = np.random.default_rng(0)
        shown = set(self.units) if self.units else set(lab.tolist())
        pools = []
        most = 0                                  # lines of the largest shown unit (for the Auto values)
        drawn = self.lines.drawn
        for k in sorted(set(lab.tolist())):
            sel = idx[lab == k]
            on = k in shown
            if not on and not self.others.isChecked():
                continue
            pick = sel if len(sel) <= drawn else np.sort(rng.choice(sel, drawn, replace=False))
            alpha, width = self.lines.draw_style(len(pick))
            color = unit_color(k, n_colors, alpha if on else max(4, alpha // 3), self.colors)
            x, y = snippets_path(t, c.waveforms[pick])
            p.plot(x, y, pen=pg.mkPen(color, width=width), connect="finite")
            if on:
                most = max(most, len(pick))
                pools.append(sel)
                mean = c.waveforms[sel].mean(axis=0)
                p.plot(t, mean, pen=pg.mkPen("w", width=5))    # a white edge keeps it apart from dense lines
                p.plot(t, mean, pen=pg.mkPen(unit_color(k, n_colors, colors=self.colors), width=2.5))
        self.lines.show_auto(most)
        self.pool = np.concatenate(pools) if pools else np.zeros(0, np.int64)
        picked = self.picked[np.isin(self.picked, idx)]
        if len(picked):
            show = picked[:MAX_PICKED_DRAWN]
            x, y = snippets_path(t, c.waveforms[show])
            p.plot(x, y, pen=pg.mkPen(plot_theme.DARK, width=1.4), connect="finite")
        self.info.setText(f"{len(picked)} picked" if len(picked) else "click or cut to pick spikes")

    def _gesture(self, kind, p0, p1, additive):
        if self.c is None or not len(self.pool) or not self.c.has_waveforms:
            return
        hits = crossing_line(self.c.waveforms[self.pool], self._t, p0, p1)
        self.spikesPicked.emit(self.pool[hits], additive)

    def _click(self, x, y, additive):
        if self.c is None or not len(self.pool) or not self.c.has_waveforms:
            return
        vb = self.plot.plotItem.getViewBox()
        (_, _), (y0, y1) = vb.viewRange()
        tol = CLICK_PX * (y1 - y0) / max(vb.height(), 1.0)
        i = nearest_waveform(self.c.waveforms[self.pool], self._t, x, y, max_dist=tol)
        if i is not None:
            self.spikesPicked.emit(self.pool[[i]], additive)
        elif not additive:
            self.spikesPicked.emit(np.zeros(0, np.int64), False)


class FeatureView(_PickView):
    def __init__(self, parent=None):
        super().__init__("polygon", "⬠ Polygon",
                         "Click the corners of a polygon around PCA points; double click (or click the first "
                         "corner)\nto pick the spikes inside. Right click or Esc drops it. Shift adds.", parent)
        self.plot.setLabel("bottom", "PC1")
        self.plot.setLabel("left", "PC2")
        self.poly_mode = self.mode
        self.mode.toggled.connect(lambda _: self.plot.cancel_polygon())
        self.plot.polygon.connect(self._polygon)

    def _polygon(self, corners, additive):
        if self.c is None or not len(self.pool):
            return
        x, y = self._xy(self.pool)
        self.spikesPicked.emit(self.pool[inside_polygon(x, y, corners)], additive)

    def _xy(self, sel):
        f = self.c.features
        if f.ndim != 2 or len(f) != self.c.n_spikes or f.shape[1] == 0:
            return np.zeros(len(sel)), np.zeros(len(sel))
        return f[sel, 0], (f[sel, 1] if f.shape[1] > 1 else np.zeros(len(sel)))

    def redraw(self):
        p = self.plot
        p.plotItem.clear()
        c, ch = self.c, self.ch
        if c is None or ch is None:
            return
        idx, lab, n_colors = channel_units(c, ch)
        shown = set(self.units) if self.units else set(lab.tolist())
        pools = []
        for k in sorted(set(lab.tolist())):
            sel = idx[lab == k]
            on = k in shown
            if not on and not self.others.isChecked():
                continue
            x, y = self._xy(sel)
            color = unit_color(k, n_colors, 170 if on else 60, self.colors)
            p.plot(x, y, pen=None, symbol="o", symbolSize=5 if on else 3, symbolPen=None,
                   symbolBrush=pg.mkBrush(color))
            if on:
                pools.append(sel)
        self.pool = np.concatenate(pools) if pools else np.zeros(0, np.int64)
        picked = self.picked[np.isin(self.picked, idx)]
        if len(picked):
            x, y = self._xy(picked)
            p.plot(x, y, pen=None, symbol="o", symbolSize=8, symbolBrush=None,
                   symbolPen=pg.mkPen(plot_theme.DARK, width=1.5))
        self.info.setText(f"{len(picked)} picked" if len(picked) else "")

    def _click(self, x, y, additive):
        if self.c is None or not len(self.pool):
            return
        px, py = self._xy(self.pool)
        vb = self.plot.plotItem.getViewBox()
        (x0, x1), (y0, y1) = vb.viewRange()
        dx = (px - x) / max(x1 - x0, 1e-12) * max(vb.width(), 1.0)       # in screen pixels
        dy = (py - y) / max(y1 - y0, 1e-12) * max(vb.height(), 1.0)
        d = dx ** 2 + dy ** 2
        i = int(np.argmin(d))
        if d[i] <= POINT_PX ** 2:
            self.spikesPicked.emit(self.pool[[i]], additive)
        elif not additive:
            self.spikesPicked.emit(np.zeros(0, np.int64), False)
