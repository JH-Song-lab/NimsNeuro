"""Feature: the band power table of a PSD (the Spectral analysis's "bands" output).

For every row of a PSD (a channel, or the mean of the channels) and every chosen band:

  * power     the PSD integrated over the band (Trapezoid, or the legacy Simpson rule: see
              band_power.py), in signal units² (e.g. µV²); "In dB" adds power_db = 10·log10(power).
  * relative  band power / total power, where total is the chosen bands added up (the relative
              powers then sum to 1), the whole spectrum (0 Hz – Nyquist), or a range of your own.

Columns: channel, (name), band, f_lo, f_hi, power, power_db, relative (only the ticked power columns;
"name" only when the channels have names).

Band settings are BandFields (band_fields.py); the power options are BandTableOptions below. Settings
that cannot be used (no band ticked, a band whose 'to' is not above its 'from', neither power
column ticked) give a warning, not an error, so the PSD and spectrogram of the viewer keep working
while a band is being edited.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nims.modlib.internal.spectral.band_fields import chosen_bands
from nims.modlib.internal.spectral.band_power import TRAPEZOID, band_power
from nims.framework.core.params import param
from nims.framework.core.warnings import warn

SUM, WHOLE, RANGE = "Sum of the bands", "Whole spectrum", "Range of my own"
TOTALS = [SUM, WHOLE, RANGE]
COLUMNS = ["channel", "name", "band", "f_lo", "f_hi", "power", "power_db", "relative"]


@dataclass
class BandTableOptions:
    absolute: bool = param(True, label="Absolute power", help="Band power in signal units² (e.g. µV²)", hidden=True)
    db: bool = param(False, label="Also in dB", help="Adds power_db = 10·log10(power)", hidden=True,
                     show=lambda p: p.absolute)
    relative: bool = param(True, label="Relative power", help="Band power / total power (0 … 1)", hidden=True)
    relative_to: str = param(SUM, label="Total power", choices=TOTALS, hidden=True,
                             help="The chosen bands added up (relative powers sum to 1), the whole spectrum, "
                                  "or a range of your own",
                             show=lambda p: p.relative)
    total_lo: float = param(0.5, label="Total from (Hz)", min=0.0, decimals=2, hidden=True,
                            show=lambda p: p.relative and p.relative_to == RANGE)
    total_hi: float = param(150.0, label="Total to (Hz)", min=0.0, decimals=2, hidden=True,
                            show=lambda p: p.relative and p.relative_to == RANGE)


def usable_bands(p, what: str = "Band power") -> list[tuple[str, float, float]]:
    """The ticked bands whose edges make sense (a warning names the others)."""
    out = []
    for name, lo, hi in chosen_bands(p, check=False):
        if hi > lo:
            out.append((name, lo, hi))
        else:
            warn(f"{what}: band {name} left out — 'to' ({hi:g} Hz) must be above 'from' ({lo:g} Hz)")
    if not out:
        warn(f"{what}: tick at least one frequency band")
    return out


def total_power(p, freqs: np.ndarray, pxx: np.ndarray, powers: list[float], method: str = TRAPEZOID) -> float:
    """Denominator of the relative power (NaN when relative power is off or the range is empty)."""
    if not p.relative:
        return float("nan")
    if p.relative_to == WHOLE:
        return band_power(freqs, pxx, float(freqs[0]), float(freqs[-1]), method)
    if p.relative_to == RANGE:
        if not p.total_hi > p.total_lo:
            return float("nan")
        return band_power(freqs, pxx, float(p.total_lo), float(p.total_hi), method)
    return float(np.nansum(powers))


def band_columns(p, freqs: np.ndarray, pxx: np.ndarray, channels: list, names: list,
                 bands: list[tuple[str, float, float]], method: str = TRAPEZOID,
                 what: str = "Band power") -> dict[str, list]:
    """Table columns {name: values} (see the module docstring); `pxx` is [channel, frequency]."""
    freqs = np.asarray(freqs, float)
    pxx = np.atleast_2d(np.asarray(pxx, np.float64))
    if not (p.absolute or p.relative):
        warn(f"{what}: tick Absolute power and / or Relative power")
    if p.relative and p.relative_to == RANGE and not p.total_hi > p.total_lo:
        warn(f"{what}: 'Total to' must be above 'Total from' — relative power left empty")
    if len(freqs) >= 2 and bands and len(pxx):
        missing = [n for n, lo, hi in bands if np.isnan(band_power(freqs, pxx[0], lo, hi))]
        if missing:
            warn(f"{what}: no power for {', '.join(missing)} — the band is above {freqs[-1]:g} Hz or narrower "
                 f"than the frequency step ({freqs[1] - freqs[0]:g} Hz; use a longer PSD segment)")
    cols = {k: [] for k in COLUMNS}
    for r, ch in enumerate(channels):
        powers = [band_power(freqs, pxx[r], lo, hi, method) for _, lo, hi in bands]
        total = total_power(p, freqs, pxx[r], powers, method)
        for (name, lo, hi), power in zip(bands, powers):
            cols["channel"].append(ch)
            cols["name"].append(names[r] if r < len(names) else "")
            cols["band"].append(name)
            cols["f_lo"].append(lo)
            cols["f_hi"].append(hi)
            cols["power"].append(power)
            cols["power_db"].append(10 * np.log10(power) if power > 0 else float("nan"))
            cols["relative"].append(power / total if total > 0 else float("nan"))
    if not any(str(n) for n in cols["name"]):
        del cols["name"]
    if not p.absolute:
        del cols["power"], cols["power_db"]
    elif not p.db:
        del cols["power_db"]
    if not p.relative:
        del cols["relative"]
    return cols


def options_dict(p) -> dict:
    """The power options of `p` (for the history step)."""
    return {k: getattr(p, k) for k in BandTableOptions.__dataclass_fields__}
