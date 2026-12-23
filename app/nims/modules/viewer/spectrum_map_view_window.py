"""Widget of the Electrode map (spectrum) view block: the power in one frequency band per channel of a
spectrum (PSD), on the channel map.

Pick the band (Delta … High Gamma, all frequencies, or your own range) and how the power is shown:
absolute (µV²), relative (% of the power at all frequencies) or in dB. Display choices as in the table
Electrode map (nims/modlib/internal/widgets/electrode_map.py). A spectrum averaged over channels has no per-channel
values to show.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from nims.api import SpectrumData
from nims.api.gui import channel_bus, register_view
from nims.modlib.internal.spectral.band_power import BANDS, band_power
from nims.modlib.internal.widgets.electrode_map import ElectrodeMapView
from nims.modules.viewer.spectrum_map_view import BLOCK_NAME

ALL_FREQS, CUSTOM = "All frequencies", "My range"
ABSOLUTE, RELATIVE, DB = "Absolute (µV²)", "Relative (% of all)", "dB (10·log10)"


def band_values(data: SpectrumData, lo: float, hi: float, how: str = ABSOLUTE) -> np.ndarray:
    """Power between lo and hi Hz of every channel (NaN when the band holds fewer than 2 frequencies)."""
    f = np.asarray(data.freqs, dtype=float)
    out = np.array([band_power(f, np.asarray(row, dtype=float), lo, hi) for row in data.psd], dtype=float)
    if how == RELATIVE:
        total = np.array([band_power(f, np.asarray(row, dtype=float), f[0], f[-1]) if len(f) else np.nan
                          for row in data.psd])
        with np.errstate(divide="ignore", invalid="ignore"):
            out = 100.0 * out / total
    elif how == DB:
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(out > 0, 10 * np.log10(np.where(out > 0, out, 1.0)), np.nan)
    return out


class SpectrumElectrodeMap(QWidget):
    def __init__(self, data: SpectrumData, parent=None):
        super().__init__(parent)
        self.data = data
        self.band = QComboBox()
        self.band.addItems([f"{n} ({lo:g}–{hi:g} Hz)" for n, lo, hi in BANDS] + [ALL_FREQS, CUSTOM])
        self.band.setCurrentIndex(2)                       # Alpha
        self.f_lo, self.f_hi = QDoubleSpinBox(), QDoubleSpinBox()
        for w, v in ((self.f_lo, 8.0), (self.f_hi, 13.0)):
            w.setRange(0, 1e6)
            w.setDecimals(1)
            w.setSuffix(" Hz")
            w.setValue(v)
            w.setKeyboardTracking(False)
            w.valueChanged.connect(self.redraw)
        self.how = QComboBox()
        self.how.addItems([ABSOLUTE, RELATIVE, DB])
        self.message = QLabel()
        self.message.setStyleSheet("color:#e53935; padding:2px 4px;")
        self.message.setVisible(False)
        self.view = ElectrodeMapView()
        self.view.channelClicked.connect(self._clicked)
        self.band.currentIndexChanged.connect(self._band_changed)
        self.how.currentIndexChanged.connect(self.redraw)
        top = QHBoxLayout()
        top.setContentsMargins(4, 2, 4, 2)
        for w in (QLabel("Band"), self.band, self.f_lo, QLabel("–"), self.f_hi, QLabel("Power"), self.how):
            top.addWidget(w)
        top.addStretch()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(top)
        lay.addWidget(self.message)
        lay.addWidget(self.view, 1)
        channel_bus.channelSelected.connect(self._from_bus)
        self._band_changed()

    def update_data(self, data: SpectrumData):
        self.data = data
        self.redraw()

    def band_range(self) -> tuple[str, float, float]:
        i = self.band.currentIndex()
        if i < len(BANDS):
            return BANDS[i]
        f = self.data.freqs
        if self.band.currentText() == ALL_FREQS and len(f):
            return ALL_FREQS, float(f[0]), float(f[-1])
        return f"{self.f_lo.value():g}–{self.f_hi.value():g} Hz", self.f_lo.value(), self.f_hi.value()

    def _band_changed(self):
        custom = self.band.currentText() == CUSTOM
        for w in (self.f_lo, self.f_hi):
            w.setEnabled(custom)
        self.redraw()

    def redraw(self):
        d = self.data
        problem = ("This spectrum is the mean of the channels: there is one value only. Untick averaging in "
                   "the spectrum block to see every channel." if d.averaged else
                   "The spectrum is empty." if not len(d.freqs) or not len(d.psd) else "")
        self.message.setText(problem)
        self.message.setVisible(bool(problem))
        if problem:
            self.view.set_values([], [], "", "")
            return
        name, lo, hi = self.band_range()
        how = self.how.currentText()
        values = band_values(d, lo, hi, how)
        power = str(getattr(d, "unit", "") or "µV²/Hz").removesuffix("/Hz")   # band power: the density × Hz
        unit = {ABSOLUTE: power, RELATIVE: "%", DB: "dB"}[how]
        self.view.set_values(list(d.channels)[:len(values)], values, f"{name} power", unit, electrodes=d.electrodes,
                             names=list(d.channel_names or [])[:len(values)])

    def _clicked(self, channel):
        win = self.window()
        if hasattr(win, "select_channel"):
            win.select_channel(channel)
        else:
            channel_bus.channelSelected.emit(channel, self)

    def _from_bus(self, channel, sender):
        if sender is self or sender is self.window():
            return
        win = self.window()
        if hasattr(win, "link_box") and not win.link_box.isChecked():
            return
        self.view.select(channel)


@register_view(BLOCK_NAME, order=40)
def open_spectrum_electrode_map(data: SpectrumData, title: str, parent):
    return SpectrumElectrodeMap(data, parent)
