"""Time-frequency images (spectrograms, ERSP …) on a pyqtgraph plot: shared by the Spectrogram view, the
Time-frequency view and the Spectral analysis window.

Evenly spaced frequencies (STFT, multitaper, linear wavelets) are drawn on a plain Hz axis. Log-spaced
frequencies (wavelets) get one equal-height image row per frequency, and the left axis is labelled with round
frequencies (1, 2, 5, 10, 20, 50 … Hz) at their place; `FreqAxis` converts Hz to the plot's y coordinate
either way, so frequency limits work the same for every method.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF

COLORMAPS = ["viridis", "plasma", "inferno", "magma", "turbo", "CET-L17"]


def uniform(freqs) -> bool:
    f = np.asarray(freqs, float)
    if len(f) < 3:
        return True
    d = np.diff(f)
    return bool(np.allclose(d, d[0], rtol=1e-3, atol=1e-9))


def nice_ticks(lo: float, hi: float) -> list[float]:
    """Round frequencies 1, 2, 5 × 10^k between lo and hi (log axis labels)."""
    if not (hi > 0) or hi < lo:
        return []
    lo = max(lo, hi * 1e-6, 1e-9)
    out = []
    for k in range(int(np.floor(np.log10(lo))) - 1, int(np.ceil(np.log10(hi))) + 1):
        for m in (1, 2, 5):
            v = m * 10.0 ** k
            if lo <= v <= hi:
                out.append(v)
    return out


class FreqAxis:
    """Hz ↔ y coordinate of a time–frequency image (Hz itself when the frequencies are even)."""

    def __init__(self, freqs):
        self.freqs = np.asarray(freqs, float)
        self.even = uniform(self.freqs)
        f = self.freqs
        self._log = not self.even and len(f) > 1 and f[0] > 0
        if not self.even:
            g = np.log(f) if self._log else f
            # row i spans [i, i+1]; its centre (i + 0.5) is frequency i; the outer edges half a step out
            self._g = np.concatenate([[g[0] - (g[1] - g[0]) / 2], g, [g[-1] + (g[-1] - g[-2]) / 2]])
            self._y = np.concatenate([[0.0], np.arange(len(f)) + 0.5, [float(len(f))]])

    @property
    def step(self) -> float:
        """Frequency step of even frequencies (1 Hz for a single frequency)."""
        f = self.freqs
        return float(f[1] - f[0]) if len(f) > 1 else 1.0

    @property
    def lowest(self) -> float:
        f = self.freqs
        if not len(f):
            return 0.0
        if self.even:
            return float(f[0]) - self.step / 2   # outer pixel edge
        return float(np.exp(self._g[0]) if self._log else self._g[0])

    @property
    def highest(self) -> float:
        f = self.freqs
        if not len(f):
            return 1.0
        if self.even:
            return float(f[-1]) + self.step / 2
        return float(np.exp(self._g[-1]) if self._log else self._g[-1])

    def y(self, hz: float) -> float:
        if self.even:
            return float(hz)
        g = np.log(max(float(hz), 1e-12)) if self._log else float(hz)
        return float(np.interp(g, self._g, self._y))

    def y_range(self, lo: float, hi: float) -> tuple[float, float]:
        """y limits for the frequency range lo … hi Hz, clipped to the frequencies present."""
        a, b = max(lo, self.lowest), min(hi, self.highest)
        if b <= a:
            a, b = self.lowest, self.highest
        return self.y(a), self.y(b)

    def ticks(self) -> list[tuple[float, str]] | None:
        """Left-axis ticks (None = the plot's own Hz ticks)."""
        if self.even:
            return None
        values = nice_ticks(self.lowest, self.highest)
        if len(values) < 3:   # narrow range: label some of the frequencies themselves
            step = max(1, len(self.freqs) // 8)
            return [(i + 0.5, f"{self.freqs[i]:.3g}") for i in range(0, len(self.freqs), step)]
        return [(self.y(v), f"{v:g}") for v in values]


def draw_tf_image(plot: pg.PlotWidget, image: pg.ImageItem, times, freqs, z_db: np.ndarray,
                  levels: tuple[float, float], centred: bool = True) -> FreqAxis:
    """Show z_db (n_freqs, n_times) at the given times / frequencies; returns the FreqAxis.
    centred: pixel centres on the frame times / frequencies (else the image spans first … last)."""
    axis = FreqAxis(freqs)
    image.setImage(z_db.T, autoLevels=False, levels=levels)
    t, f = np.asarray(times, float), axis.freqs
    left = plot.getAxis("left")
    if axis.even:
        left.setTicks(None)
        plot.setLabel("left", "Frequency", units="Hz")
        if len(t) and len(f) and (len(t) == 1 or len(f) == 1):   # a single frame or frequency
            dt = (t[1] - t[0]) if len(t) > 1 else 1.0
            image.setRect(QRectF(t[0] - dt / 2, f[0] - axis.step / 2, dt * len(t), axis.step * len(f)))
        elif len(t) > 1 and len(f) > 1:
            dt, df = t[1] - t[0], f[1] - f[0]
            if centred:
                image.setRect(QRectF(t[0] - dt / 2, f[0] - df / 2, t[-1] - t[0] + dt, f[-1] - f[0] + df))
            else:
                image.setRect(QRectF(t[0], f[0], t[-1] - t[0], f[-1] - f[0]))
    else:
        plot.setLabel("left", "Frequency (Hz)", units=None)
        left.setTicks([axis.ticks()])
        dt = (t[1] - t[0]) if len(t) > 1 else 1.0
        image.setRect(QRectF(t[0] - dt / 2, 0.0, dt * len(t), float(len(f))))
    return axis


def db_levels(sxx_db: np.ndarray) -> tuple[float, float]:
    finite = sxx_db[np.isfinite(sxx_db)]  # frames over bad intervals are NaN
    if not finite.size:
        return 0.0, 1.0
    lo, hi = float(finite.min()), float(finite.max())
    return (lo, hi) if hi > lo else (lo, lo + 1.0)
