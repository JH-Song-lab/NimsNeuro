"""Block: power spectral density (Welch). Legacy UItest.psd / pushButton_runPSD_pressed."""
from __future__ import annotations

from dataclasses import dataclass

from scipy import signal

from nims.core.channels import select_rows
from nims.core.params import param, to_dict
from nims.core.registry import processor
from nims.data import SignalData, SpectrumData


@dataclass
class PSDParams:
    segment: float = param(10.0, label="Segment length (s)", min=0.001, decimals=3,
                           help="Welch nperseg = fs × segment (legacy: 10 s)")
    channels: str = param("all", label="Channels")
    average: bool = param(False, label="Average channels", help="Legacy 'averaging': mean PSD of the channels")


@processor("PSD", inputs={"in": SignalData}, outputs={"out": SpectrumData}, params=PSDParams, category="Spectral")
def psd(p: PSDParams, **inputs) -> SpectrumData:
    """Welch power spectral density per channel (or averaged over channels)."""
    x: SignalData = inputs["in"]
    rows = select_rows(x.channels, p.channels)
    nperseg = min(int(x.fs * p.segment), x.n_samples)
    freqs, pxx = signal.welch(x.data[rows], fs=x.fs, nperseg=nperseg, axis=-1)
    channels = [x.channels[r] for r in rows]
    names = [x.channel_names[r] for r in rows] if x.channel_names else []
    if p.average:
        pxx = pxx.mean(axis=0, keepdims=True)
        channels, names = ["mean"], [f"mean of {len(rows)} ch"]
    return SpectrumData(freqs=freqs, psd=pxx, averaged=p.average,
                        **dict(x.inherit(), channels=channels, channel_names=names,
                               history=list(x.history) + [{"op": "PSD", **to_dict(p)}]))
