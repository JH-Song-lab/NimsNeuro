"""Block: FOOOF (specparam) — each power spectrum as an aperiodic 1/f background plus peaks (the oscillations);
nims/analysis/spectral/specparam.py (Donoghue et al. 2020).

Input: a spectrum (Spectral analysis "psd", or a saved Spectrum). Each channel's spectrum is fitted between `From`
and `To` Hz:
  * Aperiodic: Fixed (offset and exponent: a straight line in log-log) or Knee (a bend at low frequencies, for
    wide ranges or intracranial data). The exponent is the slope of the 1/f background (steeper = more negative
    in log-log; often related to the balance of excitation and inhibition).
  * Peaks: at most `Most peaks`, `Peak width` between its two limits (Hz), taller than `Lowest peak` (log10 power
    above the background) and than `Peak threshold` × SD of the flattened spectrum.
Bad channels are left out.

Double-click the block: its settings next to the spectrum of one channel (log10 power) with the aperiodic fit, the
whole model and the peaks marked; the fit quality is above the plot. Every change refits at once.

Output: table — `Table rows`: per channel: channel (, name), offset, knee (Knee only), exponent, r_squared, error,
n_peaks and the largest peak (peak_freq_hz, peak_power, peak_bandwidth_hz); or per peak: channel (, name), peak
(1, 2 … in frequency order), freq_hz, power, bandwidth_hz.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from nims.analysis.spectral.specparam import FIXED, KNEE, ap_fixed, ap_knee, fit_spectrum
from nims.framework.core.params import Pick, param, split_list, to_dict
from nims.framework.core.registry import processor
from nims.framework.core.warnings import warn
from nims.framework.datatype import SpectrumData, TableData
from nims.processing._block_plot import attach_plot
from nims.processing._pickers import channel_options

BLOCK_NAME = "FOOOF (specparam)"
PER_CHANNEL, PER_PEAK = "per channel", "per peak"


@dataclass
class FooofParams:
    f_lo: float = param(1.0, label="From (Hz)", min=0.0, decimals=2, help="Lowest frequency fitted")
    f_hi: float = param(50.0, label="To (Hz)", min=0.0, decimals=2, help="Highest frequency fitted")
    aperiodic: str = param(FIXED, label="Aperiodic", choices=[FIXED, KNEE],
                           help="Fixed: a straight line in log-log; Knee: with a bend at low frequencies")
    max_peaks: int = param(6, label="Most peaks", min=0, max=20)
    width_lo: float = param(0.5, label="Peak width from (Hz)", min=0.01, decimals=2,
                            help="Narrowest peak (about twice the frequency step or more)")
    width_hi: float = param(12.0, label="Peak width to (Hz)", min=0.01, decimals=2, help="Widest peak")
    min_height: float = param(0.1, label="Lowest peak (log10 power)", min=0.0, decimals=3,
                              help="Peaks must rise at least this much above the background (0.1 ≈ 26 %)")
    threshold: float = param(2.0, label="Peak threshold (SD)", min=0.0, decimals=2,
                             help="Peaks must rise this many SDs of the flattened spectrum above it")
    channels: str = param("", label="Channels", help="Channels to fit (nothing chosen = every good channel)",
                          pick=Pick("many", channel_options("in"), empty="all good", all_toggle=True))
    rows: str = param(PER_CHANNEL, label="Table rows", choices=[PER_CHANNEL, PER_PEAK],
                      help="One row per channel (background and largest peak) or one row per peak")


@dataclass
class FooofView:
    """What the window draws (attached to the output table): one fit per channel."""
    channels: list
    names: list
    fits: list                                     # SpecparamFit per channel
    texts: list = field(default_factory=list)


def describe(p: FooofParams) -> list[tuple[str, str]]:
    return [("range", f"{p.f_lo:g}–{p.f_hi:g} Hz"), ("aperiodic", "knee" if p.aperiodic == KNEE else "fixed"),
            ("peaks", f"≤ {p.max_peaks}, {p.width_lo:g}–{p.width_hi:g} Hz")]


def aperiodic_curve(fit, f: np.ndarray) -> np.ndarray:
    return (ap_knee if fit.knee else ap_fixed)(f, *fit.aperiodic)


@processor(BLOCK_NAME, inputs={"in": SpectrumData}, outputs={"table": TableData}, params=FooofParams,
           category="Spectral", window=BLOCK_NAME, describe=describe)
def fooof(p: FooofParams, **inputs) -> TableData:
    """Aperiodic (1/f) background and oscillation peaks of each spectrum."""
    s: SpectrumData = inputs["in"]
    if s.psd.size == 0 or len(s.freqs) < 2:
        raise ValueError(f"{BLOCK_NAME}: the spectrum is empty.")
    if p.f_hi <= p.f_lo:
        raise ValueError(f"{BLOCK_NAME}: 'To' must be above 'From'.")
    if p.width_hi <= p.width_lo:
        raise ValueError(f"{BLOCK_NAME}: the widest peak must be wider than the narrowest.")
    wanted = set(split_list(p.channels))
    bad = {str(c) for c in s.bad_channels}
    rows = [i for i, c in enumerate(s.channels) if (not wanted or str(c) in wanted) and str(c) not in bad]
    if not rows:
        raise ValueError(f"{BLOCK_NAME}: no channel to fit (all chosen channels are bad, or none chosen).")
    names = list(s.channel_names) if s.channel_names else []
    has_names = any(str(n) for n in names)
    knee = p.aperiodic == KNEE
    fits, notes, failed = [], set(), []
    for r in rows:
        try:
            fit = fit_spectrum(s.freqs, s.psd[r], (p.f_lo, p.f_hi), p.aperiodic, (p.width_lo, p.width_hi),
                               p.max_peaks, p.min_height, p.threshold)
        except ValueError as e:
            raise ValueError(f"{BLOCK_NAME}: channel {s.channels[r]}: {e}.") from None
        notes.update(fit.notes)
        if not np.isfinite(fit.r_squared) or fit.r_squared < 0.5:
            failed.append(str(s.channels[r]))
        fits.append(fit)
    for note in sorted(notes):
        warn(f"{BLOCK_NAME}: {note}")
    if failed:
        warn(f"{BLOCK_NAME}: poor fit (r² < 0.5) on channel(s) {', '.join(failed[:10])} — check the range")
    ids = [s.channels[r] for r in rows]
    chan_names = [str(names[r]) if r < len(names) else "" for r in rows]
    if p.rows == PER_PEAK:
        cols = {"channel": [], "name": [], "peak": [], "freq_hz": [], "power": [], "bandwidth_hz": []}
        for ch, nm, fit in zip(ids, chan_names, fits):
            for k, (cf, pw, bw) in enumerate(fit.peaks, start=1):
                cols["channel"].append(ch)
                cols["name"].append(nm)
                cols["peak"].append(k)
                cols["freq_hz"].append(round(float(cf), 4))
                cols["power"].append(round(float(pw), 4))
                cols["bandwidth_hz"].append(round(float(bw), 4))
    else:
        cols = {"channel": ids, "name": chan_names, "offset": [], "knee": [], "exponent": [], "r_squared": [],
                "error": [], "n_peaks": [], "peak_freq_hz": [], "peak_power": [], "peak_bandwidth_hz": []}
        for fit in fits:
            cols["offset"].append(round(fit.offset, 4))
            cols["knee"].append(round(fit.knee_value, 4) if knee else np.nan)
            cols["exponent"].append(round(fit.exponent, 4))
            cols["r_squared"].append(round(fit.r_squared, 5))
            cols["error"].append(round(fit.error, 5))
            cols["n_peaks"].append(int(len(fit.peaks)))
            top = fit.peaks[int(np.argmax(fit.peaks[:, 1]))] if len(fit.peaks) else (np.nan,) * 3
            cols["peak_freq_hz"].append(round(float(top[0]), 4))
            cols["peak_power"].append(round(float(top[1]), 4))
            cols["peak_bandwidth_hz"].append(round(float(top[2]), 4))
        if not knee:
            del cols["knee"]
    if not has_names:
        del cols["name"]
    step = {"op": BLOCK_NAME, **to_dict(p), "channels_fitted": len(rows)}
    table = TableData.from_columns(cols, source=dict(s.source, name=BLOCK_NAME), history=list(s.history) + [step])
    texts = [f"r² {f.r_squared:.3f} · error {f.error:.3f} · offset {f.offset:.3f}"
             + (f" · knee {f.knee_value:.3g}" if knee else "") + f" · exponent {f.exponent:.3f} · "
             + (", ".join(f"{cf:.1f} Hz ({pw:.2f})" for cf, pw, _ in f.peaks) or "no peaks")
             for f in fits]
    view = FooofView(channels=ids, names=chan_names, fits=fits, texts=texts)
    return attach_plot(table, view)
