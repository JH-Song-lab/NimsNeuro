"""Block: Oscillation events — find stretches where the amplitude of a frequency band rises well above its usual level:
hippocampal ripples (e.g. 150–250 Hz, 3 SD, ≥ 15 ms), sleep spindles (11–16 Hz, 0.5–3 s), beta bursts (13–30 Hz) …
(nims/modlib/internal/spectral/oscillation_events.py).

Each channel is band-passed (zero-phase Butterworth), its amplitude envelope taken (Hilbert), smoothed (Gaussian,
`Smooth`) and expressed in SDs above its mean over the clean data. An event is where the envelope rises above
`Detect at`; it starts and ends where the envelope falls under `Edges at`. Events closer than `Join closer than`
are joined; shorter than `Shortest` or longer than `Longest` (0 = no limit) are dropped.
  * Channels: each chosen channel on its own, or the mean envelope of the chosen channels (one event list).
  * Event time: at the envelope's peak (to align epochs on it) or at the start; the event lasts the whole stretch.
  * Artifacts: bad channels are skipped; each clean stretch is filtered on its own (its first and last 3 cycles
    are left out), so no event spans a bad interval.

Double-click the block: its settings next to the envelope of one channel (SDs) with the two thresholds and the
events shaded, and one event up close (the signal and the band-passed signal).

Outputs:
  * events — one per event, labelled `Label`, on the channel it was found on (common when channels are
    averaged), lasting the event:
    Epochs, PSTH, Event view and Stim artifact removal take it.
  * table — `Table rows`: per event: channel, event (1, 2 …), start_s, peak_s, end_s, duration_ms, peak_sd
    (envelope peak in SDs), peak_amplitude (µV, band-passed), cycles, frequency_hz (from zero crossings); or per
    channel (summary): channel, events, events_per_min, mean_duration_ms, mean_peak_sd, mean_frequency_hz.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter1d

from nims.api import signal_bytes
from nims.api import (EventData, Pick, SignalData, TableData, attach_plot, channel_options, good_segments, param,
                      processor, split_list, to_dict, warn)
from nims.modlib.internal.spectral.band_phase import band_analytic, check_band, edge_samples
from nims.modlib.internal.spectral.oscillation_events import cycles_and_frequency, find_events

BLOCK_NAME = "Oscillation events"
EACH, MEAN = "Each channel on its own", "Mean of the chosen channels"
AT_PEAK, AT_START = "Peak", "Start"
PER_EVENT, PER_CHANNEL = "per event", "per channel (summary)"
MAX_SHOWN = 200_000          # envelope points kept per channel for the window
MAX_SNIPPETS = 2000


@dataclass
class OscillationEventsParams:
    band_lo: float = param(150.0, label="Band from (Hz)", min=0.01, decimals=2,
                           help="Ripples ~150–250 Hz, spindles ~11–16 Hz, beta ~13–30 Hz")
    band_hi: float = param(250.0, label="Band to (Hz)", min=0.01, decimals=2)
    smooth_ms: float = param(4.0, label="Smooth (ms)", min=0.0, decimals=2,
                             help="Gaussian smoothing of the envelope (SD); 0 = none")
    detect_sd: float = param(3.0, label="Detect at (SD)", min=0.0, decimals=2,
                             help="An event is where the envelope rises this many SDs above its mean")
    edge_sd: float = param(1.0, label="Edges at (SD)", min=-5.0, decimals=2,
                           help="The event starts and ends where the envelope falls under this")
    min_ms: float = param(15.0, label="Shortest (ms)", min=0.0, decimals=2)
    max_ms: float = param(0.0, label="Longest (ms)", min=0.0, decimals=2, help="0 = no limit")
    gap_ms: float = param(15.0, label="Join closer than (ms)", min=0.0, decimals=2)
    channels: str = param("", label="Channels", help="Channels searched (nothing chosen = every good channel)",
                          pick=Pick("many", channel_options("in"), empty="all good", all_toggle=True))
    combine: str = param(EACH, label="Channels", choices=[EACH, MEAN],
                         help="Each channel its own events, or one event list from the mean envelope")
    time_at: str = param(AT_PEAK, label="Event time at", choices=[AT_PEAK, AT_START])
    label: str = param("event", label="Label", recording=False, help="Label of the events (e.g. ripple, spindle)")
    rows: str = param(PER_EVENT, label="Table rows", choices=[PER_EVENT, PER_CHANNEL])


@dataclass
class OscillationView:
    """What the window draws (attached to the output table): one entry per searched channel (or the mean)."""
    names: list
    t: list                                        # time (s) of the shown envelope points, per channel
    env: list                                      # envelope in SDs (shown points), per channel
    events: list                                   # [(start_s, peak_s, end_s)] per channel
    snippets: list = field(default_factory=list)  # per channel: [(t, raw, filtered)] per event (up to MAX_SNIPPETS)
    detect: float = 3.0
    edge: float = 1.0


def describe(p: OscillationEventsParams) -> list[tuple[str, str]]:
    return [("band", f"{p.band_lo:g}–{p.band_hi:g} Hz"), ("detect", f"{p.detect_sd:g} SD, edges {p.edge_sd:g} SD"),
            ("label", p.label or "event")]


def _rows(x: SignalData, text: str) -> list[int]:
    by_id = {str(c): i for i, c in enumerate(x.channels)}
    names = split_list(text)
    unknown = [n for n in names if n not in by_id]
    if unknown:
        raise ValueError(f"{BLOCK_NAME}: unknown channel(s) {', '.join(unknown)}.")
    rows = [by_id[n] for n in names] if names else list(range(x.n_channels))
    bad = {str(c) for c in x.bad_channels}
    kept = [r for r in rows if str(x.channels[r]) not in bad]
    if len(kept) < len(rows):
        warn(f"{BLOCK_NAME}: skipped {len(rows) - len(kept)} bad channel(s)")
    if not kept:
        raise ValueError(f"{BLOCK_NAME}: no good channel to search.")
    return kept


def _shown(t: np.ndarray, env: np.ndarray):
    """Envelope points for the window: every sample, or the largest of each bin of a long recording."""
    if len(env) <= MAX_SHOWN:
        return t.astype(np.float64), env.astype(np.float32)
    k = int(np.ceil(len(env) / MAX_SHOWN))
    n = len(env) // k * k
    e = np.nan_to_num(env[:n], nan=-np.inf).reshape(-1, k).max(axis=1)
    e[np.isinf(e)] = np.nan
    return t[:n:k].astype(np.float64), e.astype(np.float32)


def memory(p: OscillationEventsParams, inputs) -> int:
    """Bytes needed: band-passed signal, envelope and its smoothing for every channel (float64)."""
    return 19 * signal_bytes(inputs.get("in"))


@processor(BLOCK_NAME, inputs={"in": SignalData}, outputs={"events": EventData, "table": TableData},
           params=OscillationEventsParams, window=BLOCK_NAME, describe=describe, memory=memory)
def oscillation_events(p: OscillationEventsParams, **inputs) -> dict:
    """Events where a band's amplitude rises above its usual level (ripples, spindles, bursts)."""
    x: SignalData = inputs["in"]
    if x.n_channels == 0 or x.n_samples == 0:
        raise ValueError("The input has no data")
    check_band(x.fs, p.band_lo, p.band_hi, BLOCK_NAME)
    if p.edge_sd > p.detect_sd:
        raise ValueError(f"{BLOCK_NAME}: 'Edges at' must not be above 'Detect at'.")
    rows = _rows(x, p.channels)
    n, fs = x.n_samples, x.fs
    edge = edge_samples(fs, p.band_lo)
    amp = np.full((len(rows), n), np.nan, np.float32)
    filt = np.full((len(rows), n), np.nan, np.float32)
    used = 0
    for a, b in good_segments(x, 1, rows=rows):
        if b - a <= 2 * edge + 1:
            continue
        z = band_analytic(x.data[rows, a:b], fs, p.band_lo, p.band_hi)
        amp[:, a + edge:b - edge] = np.abs(z[:, edge:-edge])
        filt[:, a + edge:b - edge] = z.real[:, edge:-edge]
        used += b - a - 2 * edge
    if not used:
        raise ValueError(f"{BLOCK_NAME}: no clean stretch is long enough (more than 6 cycles of {p.band_lo:g} Hz).")
    if p.smooth_ms > 0:
        sd = p.smooth_ms / 1000.0 * fs
        ok = np.isfinite(amp)
        num = gaussian_filter1d(np.where(ok, amp, 0.0), sd, axis=1)
        den = gaussian_filter1d(ok.astype(float), sd, axis=1)
        amp = np.where(ok, num / np.maximum(den, 1e-12), np.nan).astype(np.float32)
    if p.combine == MEAN and len(rows) > 1:
        with warnings.catch_warnings():               # the trimmed edges are NaN on every channel
            warnings.simplefilter("ignore", RuntimeWarning)
            amp = np.nanmean(amp, axis=0, keepdims=True)
            filt = np.nanmean(filt, axis=0, keepdims=True)
        names = ["mean of " + ", ".join(str(x.channels[r]) for r in rows)] if len(rows) > 1 else [x.channels[rows[0]]]
        raw_rows = [rows]
    else:
        names = [x.channels[r] for r in rows]
        raw_rows = [[r] for r in rows]
    t_all = x.t0 + np.arange(n) / fs
    minutes = used / fs / 60.0
    ev_t, ev_d, ev_c = [], [], []
    per = {k: [] for k in ("channel", "event", "start_s", "peak_s", "end_s", "duration_ms", "peak_sd",
                           "peak_amplitude", "cycles", "frequency_hz")}
    summary = {k: [] for k in ("channel", "events", "events_per_min", "mean_duration_ms", "mean_peak_sd",
                               "mean_frequency_hz")}
    v_t, v_env, v_events, v_snips = [], [], [], []
    label = (p.label or "event").strip() or "event"
    with np.errstate(invalid="ignore"):
        for k, name in enumerate(names):
            on = x.channels[raw_rows[k][0]] if len(raw_rows[k]) == 1 else None  # a mean of channels: common
            e = amp[k]
            mu, sd = np.nanmean(e), np.nanstd(e)
            env_z = (e - mu) / sd if sd > 0 else np.zeros_like(e)
            found = find_events(env_z, fs, p.detect_sd, p.edge_sd, p.min_ms, p.max_ms, p.gap_ms)
            raw = x.data[raw_rows[k]].mean(axis=0) if len(raw_rows[k]) > 1 else x.data[raw_rows[k][0]]
            durs, peaks_sd, freqs, spans, snips = [], [], [], [], []
            for i, (a, pk, b) in enumerate(found, start=1):
                cyc, freq = cycles_and_frequency(filt[k, a:b], fs)
                dur = (b - a) / fs * 1000.0
                per["channel"].append(name)
                per["event"].append(i)
                per["start_s"].append(float(t_all[a]))
                per["peak_s"].append(float(t_all[pk]))
                per["end_s"].append(float(t_all[min(b, n - 1)]))
                per["duration_ms"].append(round(dur, 3))
                per["peak_sd"].append(round(float(env_z[pk]), 3))
                per["peak_amplitude"].append(round(float(np.nanmax(np.abs(filt[k, a:b]))), 3))
                per["cycles"].append(cyc)
                per["frequency_hz"].append(round(freq, 3) if np.isfinite(freq) else np.nan)
                durs.append(dur)
                peaks_sd.append(float(env_z[pk]))
                freqs.append(freq)
                at = pk if p.time_at == AT_PEAK else a
                ev_t.append(float(t_all[at]))
                ev_d.append((b - a) / fs)
                ev_c.append(on)
                spans.append((float(t_all[a]), float(t_all[pk]), float(t_all[min(b, n - 1)])))
                if len(snips) < MAX_SNIPPETS:
                    half = max(int(0.1 * fs), b - a)
                    lo, hi = max(0, pk - half), min(n, pk + half)
                    snips.append((t_all[lo:hi].astype(np.float64), np.asarray(raw[lo:hi], np.float32),
                                  filt[k, lo:hi].copy()))
            summary["channel"].append(name)
            summary["events"].append(len(found))
            summary["events_per_min"].append(len(found) / minutes if minutes > 0 else np.nan)
            summary["mean_duration_ms"].append(float(np.mean(durs)) if durs else np.nan)
            summary["mean_peak_sd"].append(float(np.mean(peaks_sd)) if peaks_sd else np.nan)
            summary["mean_frequency_hz"].append(float(np.nanmean(freqs)) if freqs and np.isfinite(freqs).any()
                                                else np.nan)
            st, se = _shown(t_all, env_z)
            v_t.append(st)
            v_env.append(se)
            v_events.append(spans)
            v_snips.append(snips)
    step = {"op": BLOCK_NAME, **to_dict(p), "events": len(ev_t), "channels": len(names)}
    history = list(x.history) + [step]
    events = EventData(times=np.array(ev_t), labels=[label] * len(ev_t), durations=np.array(ev_d), channels=ev_c,
                       source=dict(x.source, name=BLOCK_NAME), history=history)
    cols = per if p.rows == PER_EVENT else summary
    table = TableData.from_columns(cols, ids=[c for c in ("channel", "event") if c in cols],
                                   info=["start_s", "peak_s", "end_s"],
                                   source=dict(x.source, name=BLOCK_NAME), history=history)
    view = OscillationView(names=names, t=v_t, env=v_env, events=v_events, snippets=v_snips, detect=p.detect_sd,
                           edge=p.edge_sd)
    return {"events": events, "table": attach_plot(table, view)}
