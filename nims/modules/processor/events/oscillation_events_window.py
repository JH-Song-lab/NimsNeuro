"""Window of the Oscillation events block (double-click the block): its settings on the left; on the right the band's
envelope of the channel picked in the Channel box over the recording (SDs above its mean) with the two thresholds
(Detect at, Edges at) and the events shaded, and below, the event picked in the Event box up close — the signal and
the band-passed signal around the event's peak, the event shaded. Clicking near an event in the envelope picks it.
Choices only change the drawing and are kept while the results change; the block attaches what is drawn to its
table (OscillationView, nims/modules/processor/events/oscillation_events.py).
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QSplitter, QVBoxLayout, QWidget

from nims.api.gui import SettingsPlotWindow, controls_row, keep_choice, link_time_axis, plot_theme, register_window
from nims.modlib.internal.plots.plot_helpers import fast_plot
from nims.modules.processor.events.oscillation_events import BLOCK_NAME, OscillationView

ENV = plot_theme.CATEGORICAL[0]
EVENT = plot_theme.CATEGORICAL[1]


@register_window(BLOCK_NAME)
class OscillationEventsWindow(SettingsPlotWindow):
    size = (1300, 780)

    def build_plot(self, panel: QWidget):
        self.channel_combo = QComboBox()
        self.channel_combo.setMinimumContentsLength(8)
        self.channel_combo.currentIndexChanged.connect(lambda *_: self.redraw())
        self.event_combo = QComboBox()
        self.event_combo.setMinimumContentsLength(12)
        self.event_combo.currentIndexChanged.connect(lambda *_: self._draw_event())
        self.info.setWordWrap(True)
        self.env_plot = pg.PlotWidget(title="Band envelope")
        fast_plot(self.env_plot)
        self.env_plot.setLabel("bottom", "Time (s)")   # plain seconds: recordings often start at 3000 s (no "ks")
        link_time_axis(self.env_plot)   # Link time (window header); the event plot stays on its event
        self.env_plot.setLabel("left", "Envelope (SD)")
        self.env_plot.setMouseEnabled(y=False)
        self.env_plot.scene().sigMouseClicked.connect(self._clicked)
        self.event_plot = pg.PlotWidget(title="Event")
        self.event_plot.setLabel("bottom", "Time (s)")   # plain seconds: recordings often start at 3000 s (no "ks")
        self.event_plot.setLabel("left", "µV")
        self.event_plot.addLegend(offset=(-10, 10))
        split = QSplitter(Qt.Vertical)
        split.addWidget(self.env_plot)
        split.addWidget(self.event_plot)
        split.setSizes([320, 300])
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(4, 0, 4, 4)
        lay.addLayout(controls_row("Channel", self.channel_combo, "Event", self.event_combo))
        lay.addWidget(self.info)
        lay.addWidget(split, 1)

    def _channel(self) -> int:
        view = self.view
        i = self.channel_combo.currentIndex()
        return i if isinstance(view, OscillationView) and 0 <= i < len(view.names) else -1

    def _clicked(self, ev):
        i = self._channel()
        if i < 0 or not self.view.events[i]:
            return
        pos = self.env_plot.plotItem.vb.mapSceneToView(ev.scenePos())
        peaks = np.array([pk for _, pk, _ in self.view.events[i]])
        self.event_combo.setCurrentIndex(int(np.argmin(np.abs(peaks - pos.x()))))

    def draw(self, view):
        if not hasattr(self, "env_plot"):
            return
        self.env_plot.plotItem.clear()
        if not isinstance(view, OscillationView) or not view.names:
            self.event_plot.plotItem.clear()
            self.info.setText("waiting for the result…")
            return
        keep_choice(self.channel_combo, [str(n) for n in view.names])
        i = self._channel()
        if i < 0:
            return
        c = pg.mkColor(EVENT)
        c.setAlpha(80)
        for a, _, b in view.events[i]:
            region = pg.LinearRegionItem(values=(a, max(b, a + 1e-4)), movable=False, brush=pg.mkBrush(c),
                                         pen=pg.mkPen(None))
            region.setZValue(-10)
            self.env_plot.addItem(region)
        self.env_plot.plot(view.t[i], view.env[i], pen=pg.mkPen(ENV, width=1), connect="finite", name="envelope")
        for level, name, style in ((view.detect, "detect", Qt.DashLine), (view.edge, "edges", Qt.DotLine)):
            # the label's text starts at the line's left end (centred on it, its first letters were cut off)
            self.env_plot.addItem(pg.InfiniteLine(level, angle=0, pen=pg.mkPen(plot_theme.DARK, style=style),
                                                  label=f"{name} {level:g} SD",
                                                  labelOpts={"position": 0.02, "color": plot_theme.DARK,
                                                             "anchors": [(0, 1), (0, 1)]}))
        events = view.events[i]
        self.env_plot.setTitle(f"Band envelope — {view.names[i]}")
        keep_choice(self.event_combo, [f"{k}: {pk:.3f} s ({(b - a) * 1000:.0f} ms)"
                                       for k, (a, pk, b) in enumerate(events, start=1)])
        span = (view.t[i][-1] - view.t[i][0]) / 60.0 if len(view.t[i]) > 1 else 0.0
        rate = f" · {len(events) / span:.2f} / min" if span > 0 else ""
        self.info.setText(f"{view.names[i]}: {len(events)} events{rate}")
        self._draw_event()

    def _draw_event(self):
        self.event_plot.plotItem.clear()
        i = self._channel()
        if i < 0:
            return
        k = self.event_combo.currentIndex()
        snips = self.view.snippets[i]
        if not 0 <= k < len(snips):
            self.event_plot.setTitle("Event — none")
            return
        a, pk, b = self.view.events[i][k]
        t, raw, filt = snips[k]
        c = pg.mkColor(EVENT)
        c.setAlpha(60)
        region = pg.LinearRegionItem(values=(a, max(b, a + 1e-4)), movable=False, brush=pg.mkBrush(c),
                                     pen=pg.mkPen(None))
        region.setZValue(-10)
        self.event_plot.addItem(region)
        self.event_plot.plot(t, raw, pen=pg.mkPen((140, 140, 140), width=1), name="signal")
        self.event_plot.plot(t, filt, pen=pg.mkPen(ENV, width=1.5), name="band-passed", connect="finite")
        self.event_plot.setTitle(f"Event {k + 1} — peak at {pk:.3f} s, {(b - a) * 1000:.1f} ms")
