"""Scope: event raster — one row per label, a tick per event (absolute time), with a table of counts.

Ctrl+wheel zooms time, wheel / ← → move through it (nims/gui/widgets/time_nav.py)."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from nims.data import EventData

from ..widgets.time_nav import TimeNav
from .plot_helpers import channel_color
from .registry import register_scope


class EventsScope(QWidget):
    def __init__(self, data: EventData, parent=None):
        super().__init__(parent)
        self.plot = pg.PlotWidget()
        self.plot.setLabel("bottom", "Time", units="s")
        self.plot.setMouseEnabled(x=True, y=False)
        self.nav = TimeNav(self.plot)
        self.nav.on_shift_wheel = lambda _n: None   # rows are fixed
        self.info = QLabel()
        self.info.setStyleSheet("color:#607d8b; padding:2px 4px;")
        lay = QVBoxLayout(self)
        lay.addWidget(self.info)
        lay.addWidget(self.plot)
        self.update_data(data)

    def update_data(self, data: EventData):
        self.data = data
        self.plot.clear()
        labels = list(dict.fromkeys(data.labels))
        n = max(len(labels), 1)
        for i, lab in enumerate(labels):
            t = data.times[[j for j, s in enumerate(data.labels) if s == lab]]
            x = np.repeat(t, 3)
            y = np.tile([-i - 0.4, -i + 0.4, np.nan], len(t))
            self.plot.plot(x, y, pen=pg.mkPen(channel_color(i, n), width=2), connect="finite")
        self.plot.getAxis("left").setTicks([[(-i, lab or "(no label)") for i, lab in enumerate(labels)]])
        self.plot.setYRange(-len(labels) + 0.4, 0.6, padding=0.05)
        counts = ", ".join(f"{lab or '(no label)'}: {c}" for lab, c in data.label_counts().items())
        self.info.setText(f"{data.n_events} events — {counts}" if data.n_events else "no events")


@register_scope("Event raster", EventData, order=10)
def open_events(data: EventData, title: str, parent):
    return EventsScope(data, parent)
