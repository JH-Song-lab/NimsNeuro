"""Scope: spike waveforms of one channel (legacy "Spike analysis" spike scope)."""
from __future__ import annotations

from PySide6.QtWidgets import QSpinBox, QVBoxLayout, QWidget

from nims.data import SpikeData

from .plot_helpers import ChannelPicker, controls_row
from .registry import register_scope
from .spike_plot import SpikePlot


class SpikeWaveformsScope(QWidget):
    def __init__(self, data: SpikeData, parent=None):
        super().__init__(parent)
        self.data = data
        rows, labels = self._rows(data)
        self.picker = ChannelPicker(data, lambda r: self.refresh(), rows=rows)
        for i, text in enumerate(labels):
            self.picker.combo.setItemText(i, text)
        self.max_spikes = QSpinBox()
        self.max_spikes.setRange(10, 1_000_000)
        self.max_spikes.setValue(5000)
        self.max_spikes.setToolTip("Draw at most this many spikes (random subset); the mean uses all")
        self.max_spikes.valueChanged.connect(lambda _: self.refresh())
        self.plot = SpikePlot()
        lay = QVBoxLayout(self)
        lay.addLayout(controls_row(self.picker, "Max drawn", self.max_spikes))
        lay.addWidget(self.plot)
        self.refresh()

    @staticmethod
    def _rows(data: SpikeData):
        counts = data.counts()
        rows = [i for i, c in enumerate(data.channels) if counts.get(c, 0) > 0] or list(range(data.n_channels))
        return rows, [f"{data.channel_label(r)}  (n={counts.get(data.channels[r], 0)})" for r in rows]

    def update_data(self, data: SpikeData):
        """Live update: keep the selected channel (if it still has spikes) and the zoom."""
        self.data = data
        rows, labels = self._rows(data)
        self.picker.set_data(data, rows, labels)
        self.refresh()

    def refresh(self):
        row = self.picker.current_row()
        if row >= 0:
            self.plot.show_channel(self.data, self.data.channels[row], self.max_spikes.value())


@register_scope("Spike waveforms", SpikeData, order=10)
def open_spike_waveforms(data: SpikeData, title: str, parent):
    return SpikeWaveformsScope(data, parent)
