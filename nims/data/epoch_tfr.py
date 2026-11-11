"""Event-related time–frequency of epochs (output of the Epoch time-frequency block).

    ersp  (n_channels, n_freqs, n_times)  mean power over epochs, after the baseline correction
                                          (`baseline`: "none" = power, "percent change" = %, "dB")
    itc   (n_channels, n_freqs, n_times)  inter-trial phase coherence, 0 (random phase) … 1 (locked)
    freqs (Hz), times (s from the event onset)
    method "Morlet wavelet" (default, also for files saved before the method existed), "STFT" or
           "Multitaper"; with STFT / multitaper, time points whose window does not fit inside the
           epoch are NaN (shown blank)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .base import register_data_type
from .channel_data import ChannelData

UNITS = {"none": "power", "percent change": "%", "dB": "dB"}


@register_data_type
@dataclass
class EpochTfrData(ChannelData):
    kind = "epoch_tfr"
    label = "Epoch TFR"
    freqs: np.ndarray = field(default_factory=lambda: np.zeros(0))
    times: np.ndarray = field(default_factory=lambda: np.zeros(0))
    ersp: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0), np.float32))
    itc: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0), np.float32))
    baseline: str = "none"
    n_epochs: int = 0
    method: str = "Morlet wavelet"

    @property
    def unit(self) -> str:
        return UNITS.get(self.baseline, "")

    def summary(self) -> dict:
        f, t = self.freqs, self.times
        return {"type": self.label, "channels": self.n_channels, "epochs": self.n_epochs, "method": self.method,
                "freqs": f"{f[0]:g}–{f[-1]:g} Hz ({len(f)})" if len(f) else "-",
                "window": f"{t[0]:g} … {t[-1]:g} s" if len(t) else "-",
                "baseline": self.baseline}

    def details(self) -> dict:
        d = self._common_details()
        d["memory"] = f"{(self.ersp.nbytes + self.itc.nbytes) / 1e6:.1f} MB"
        d["freqs (Hz)"] = [round(float(v), 3) for v in self.freqs]
        return self._tail_details(d)

    def _arrays(self):
        return {"freqs": self.freqs, "times": self.times, "ersp": self.ersp, "itc": self.itc}

    def _meta(self):
        return dict(self._common_meta(), baseline=self.baseline, n_epochs=int(self.n_epochs),
                    method=self.method)

    @classmethod
    def _from_saved(cls, arrays, meta):
        return cls(**arrays, **meta)
