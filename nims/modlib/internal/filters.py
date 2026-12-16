"""Filter design helpers shared by the blocks that filter (Frequency filter, Hilbert, ...).

Edges are given as low / high cut in Hz, 0 = that edge off: both -> band-pass, only low -> high-pass,
only high -> low-pass, none -> no filter.
"""
from __future__ import annotations

from scipy import signal


def check_edges(fs: float, low: float, high: float):
    """Readable ValueError for impossible edges (0 = that edge off)."""
    nyq = fs / 2
    for name, f in (("Low cut", low), ("High cut", high)):
        if f >= nyq:
            raise ValueError(f"{name} {f:g} Hz must be below Nyquist ({nyq:g} Hz).")
    if low > 0 and high > 0 and low >= high:
        raise ValueError(f"Low cut ({low:g} Hz) must be below High cut ({high:g} Hz).")


def filter_band(low: float, high: float):
    """(btype, Wn) for the edges, or None when both are 0."""
    if low > 0 and high > 0:
        return "bandpass", [low, high]
    if low > 0:
        return "highpass", low
    if high > 0:
        return "lowpass", high
    return None


def butter_sos(fs: float, low: float, high: float, order: int):
    """Butterworth SOS: band-pass with both edges, high-pass with only `low`, low-pass with only `high`
    (0 = that edge off); None when both are 0. Raises a readable ValueError for impossible edges."""
    check_edges(fs, low, high)
    band = filter_band(low, high)
    if band is None:
        return None
    return signal.butter(order, band[1], btype=band[0], fs=fs, output="sos")
