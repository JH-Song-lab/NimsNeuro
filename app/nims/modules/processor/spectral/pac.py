"""Block: Phase-amplitude coupling — does the amplitude of a fast rhythm follow the phase of a slow one (e.g. gamma
riding on theta)? Tort modulation index, nims/modlib/internal/spectral/pac.py.

The slow (phase) band and the fast (amplitude) band are band-passed (zero-phase Butterworth) and their phase /
amplitude taken from the Hilbert transform. The phase is cut into `Phase bins` bins and the mean amplitude per bin
gives the phase-amplitude distribution; MI = how far it is from flat (0 = no coupling).
  * Pairs: each channel's amplitude with its own phase, or the phase of one channel (e.g. a theta reference) with
    the amplitude of each channel.
  * Surrogates: the amplitude shifted in time against the phase by random lags, `Surrogates` times: z-score and
    p-value of the MI against these (0 = off). `Seed` makes them repeatable.
  * Comodulogram: MI for a grid of phase frequencies × amplitude frequencies (each `width` Hz wide) — where the
    coupling is. The amplitude band should be at least twice as wide as the phase frequency.
  * Artifacts: bad channels are skipped; each clean stretch is filtered on its own and the first and last
    3 cycles of the slowest band are left out. Samples that are not numbers (NaN / inf, e.g. from an Expression)
    end a stretch like a bad interval (a filter would spread them), with a warning.

Double-click the block: its settings next to the phase-amplitude distribution of one pair (bars over two cycles,
with a cosine for reference) and, when computed, its comodulogram.

Output: table — `Table rows`: per pair: phase_channel, amp_channel, phase_lo, phase_hi, amp_lo, amp_hi, mi,
preferred_phase_rad (the phase bin with the most amplitude; 0 = the slow wave's peak), and with surrogates mi_z,
p_value; or per frequency pair (comodulogram): phase_channel, amp_channel, phase_hz, amp_hz, mi.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from nims.api import (Pick, SignalData, TableData, attach_plot, channel_options, good_segments, param, processor,
                      progress, split_list, to_dict, warn)
from nims.modlib.internal.spectral.band_phase import band_analytic, check_band, edge_samples
from nims.modlib.internal.spectral.pac import modulation_index, preferred_phase, surrogate_mis

BLOCK_NAME = "Phase-amplitude coupling"
SAME, ONE_PHASE = "Each channel with itself", "Phase from one channel"
PER_PAIR, PER_FREQ = "per pair", "per frequency pair (comodulogram)"


@dataclass
class PacParams:
    phase_lo: float = param(4.0, label="Phase band from (Hz)", min=0.01, decimals=2)
    phase_hi: float = param(8.0, label="Phase band to (Hz)", min=0.01, decimals=2)
    amp_lo: float = param(30.0, label="Amplitude band from (Hz)", min=0.01, decimals=2)
    amp_hi: float = param(80.0, label="Amplitude band to (Hz)", min=0.01, decimals=2)
    pairing: str = param(SAME, label="Pairs", choices=[SAME, ONE_PHASE],
                         help="Each channel's own phase, or the phase of one channel for every channel's amplitude")
    phase_channel: str = param("", label="Phase channel", help="The channel whose slow rhythm gives the phase",
                               pick=Pick("one", channel_options("in"), empty="(choose)"),
                               show=lambda p: p.pairing == ONE_PHASE)
    channels: str = param("", label="Channels", help="Channels whose amplitude is used (nothing chosen = every good one)",
                          pick=Pick("many", channel_options("in"), empty="all good", all_toggle=True))
    n_bins: int = param(18, label="Phase bins", min=4, max=72)
    surrogates: int = param(0, label="Surrogates", min=0, max=10000,
                            help="Time-shifted copies for a z-score and p-value of the MI (0 = off; 200 is usual)")
    seed: int = param(0, label="Seed", min=0, max=2 ** 31 - 1, show=lambda p: p.surrogates > 0)
    comodulogram: bool = param(False, label="Comodulogram",
                               help="Also the MI for a grid of phase × amplitude frequencies")
    como_phase_from: float = param(2.0, label="   Phase from (Hz)", min=0.01, decimals=2,
                                   show=lambda p: p.comodulogram)
    como_phase_to: float = param(14.0, label="   Phase to (Hz)", min=0.01, decimals=2, show=lambda p: p.comodulogram)
    como_phase_step: float = param(1.0, label="   Phase step (Hz)", min=0.01, decimals=2,
                                   show=lambda p: p.comodulogram)
    como_phase_width: float = param(2.0, label="   Phase width (Hz)", min=0.01, decimals=2,
                                    show=lambda p: p.comodulogram)
    como_amp_from: float = param(30.0, label="   Amplitude from (Hz)", min=0.01, decimals=2,
                                 show=lambda p: p.comodulogram)
    como_amp_to: float = param(150.0, label="   Amplitude to (Hz)", min=0.01, decimals=2, show=lambda p: p.comodulogram)
    como_amp_step: float = param(10.0, label="   Amplitude step (Hz)", min=0.01, decimals=2,
                                 show=lambda p: p.comodulogram)
    como_amp_width: float = param(30.0, label="   Amplitude width (Hz)", min=0.01, decimals=2,
                                  show=lambda p: p.comodulogram)
    rows: str = param(PER_PAIR, label="Table rows", choices=[PER_PAIR, PER_FREQ],
                      help="One row per channel pair, or one row per pair × phase frequency × amplitude frequency",
                      show=lambda p: p.comodulogram)


@dataclass
class PacView:
    """What the window draws (attached to the output table): one entry per channel pair."""
    labels: list                                   # "phase 3 → amp 5" or "5"
    dists: np.ndarray                              # (n_pairs, n_bins) phase-amplitude distribution
    mis: np.ndarray                                # (n_pairs,)
    z: np.ndarray                                  # (n_pairs,) NaN without surrogates
    phase_freqs: np.ndarray = field(default_factory=lambda: np.zeros(0))
    amp_freqs: np.ndarray = field(default_factory=lambda: np.zeros(0))
    como: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0)))   # (n_pairs, n_phase, n_amp)


def describe(p: PacParams) -> list[tuple[str, str]]:
    pairs = "own phase" if p.pairing == SAME else f"phase of {p.phase_channel or '?'}"
    return [("phase", f"{p.phase_lo:g}–{p.phase_hi:g} Hz"), ("amplitude", f"{p.amp_lo:g}–{p.amp_hi:g} Hz"),
            ("pairs", pairs)]


def _grid(a: float, b: float, step: float) -> np.ndarray:
    if b < a or step <= 0:
        raise ValueError(f"{BLOCK_NAME}: comodulogram range {a:g}–{b:g} Hz with step {step:g} Hz is empty.")
    return np.round(np.arange(a, b + step / 2, step), 6)


def _rows(x: SignalData, p: PacParams) -> tuple[list[int], list[tuple[int, int]]]:
    """(data rows used, [(phase row, amplitude row)])."""
    by_id = {str(c): i for i, c in enumerate(x.channels)}
    bad = {str(c) for c in x.bad_channels}
    names = split_list(p.channels)
    unknown = [n for n in names if n not in by_id]
    if unknown:
        raise ValueError(f"{BLOCK_NAME}: unknown channel(s) {', '.join(unknown)}.")
    amp_rows = [by_id[n] for n in names] if names else list(range(x.n_channels))
    skipped = [r for r in amp_rows if str(x.channels[r]) in bad]
    amp_rows = [r for r in amp_rows if str(x.channels[r]) not in bad]
    if skipped:
        warn(f"{BLOCK_NAME}: skipped {len(skipped)} bad channel(s)")
    if not amp_rows:
        raise ValueError(f"{BLOCK_NAME}: no good channel to use.")
    if p.pairing == ONE_PHASE:
        ref = str(p.phase_channel).strip()
        if not ref:
            raise ValueError(f"{BLOCK_NAME}: choose the phase channel.")
        if ref not in by_id:
            raise ValueError(f"{BLOCK_NAME}: phase channel {ref} is not in the data.")
        if ref in bad:
            raise ValueError(f"{BLOCK_NAME}: phase channel {ref} is marked bad.")
        pr = by_id[ref]
        return sorted(set(amp_rows) | {pr}), [(pr, r) for r in amp_rows]
    return amp_rows, [(r, r) for r in amp_rows]


def _collect(x: SignalData, rows: list[int], bands: list[tuple[float, float]], edge: int,
             report: bool = True) -> list[np.ndarray]:
    """For each band, the analytic signal of `rows` over every clean stretch (edges trimmed), joined in time.
    Samples that are not numbers (NaN / inf) end a stretch of their own channel like a bad interval (a filter would
    spread them over the whole stretch): that channel is NaN there and around them, the other channels are as
    without them; pairs with a NaN side are left out of the distributions."""
    parts = [[] for _ in bands]
    not_numbers = 0
    for a, b in good_segments(x, 1, rows=()):      # not numbers: per channel below
        if b - a <= 2 * edge + 1:
            continue
        seg = np.asarray(x.data[rows, a:b])
        ok = np.isfinite(seg)
        if ok.all():
            for k, (lo, hi) in enumerate(bands):
                parts[k].append(band_analytic(seg, x.fs, lo, hi)[:, edge:-edge])
            continue
        not_numbers += int(ok.size - np.count_nonzero(ok))
        outs = [np.full(seg.shape, np.nan + 0j) for _ in bands]
        fine = ok.all(axis=1)                       # channels without NaN here: together, as without NaN
        if fine.any():
            for k, (lo, hi) in enumerate(bands):
                outs[k][fine] = band_analytic(seg[fine], x.fs, lo, hi)
        for i in np.flatnonzero(~fine):
            run_edges = np.flatnonzero(np.diff(np.concatenate([[0], ok[i].astype(np.int8), [0]])))
            for d, e in zip(run_edges[::2], run_edges[1::2]):
                if e - d <= 2 * edge + 1:
                    continue
                for k, (lo, hi) in enumerate(bands):
                    z = band_analytic(seg[i:i + 1, d:e], x.fs, lo, hi)[0]
                    outs[k][i, d + edge:e - edge] = z[edge:-edge]
        for k in range(len(bands)):
            parts[k].append(outs[k][:, edge:-edge])
    if not_numbers and report:
        warn(f"{BLOCK_NAME}: {not_numbers} sample(s) are not numbers (NaN / inf) and were left out like bad "
             f"intervals")
    if not parts[0]:
        raise ValueError(f"{BLOCK_NAME}: no clean stretch is long enough (it needs more than 6 cycles of the "
                         f"slowest band between bad intervals).")
    return [np.concatenate(ps, axis=1) for ps in parts]


def memory(p: PacParams, inputs) -> int:
    """Bytes needed: the analytic signal of every channel in every band for the whole recording (complex), more
    with the comodulogram's bands."""
    x = inputs.get("in")
    extra = 0
    if p.comodulogram:
        try:
            extra = len(_grid(p.como_phase_from, p.como_phase_to, p.como_phase_step)) \
                + len(_grid(p.como_amp_from, p.como_amp_to, p.como_amp_step))
        except ValueError:
            extra = 0
    return x.n_channels * x.n_samples * (75 + 24 * extra)


@processor(BLOCK_NAME, inputs={"in": SignalData}, outputs={"table": TableData}, params=PacParams,
           window=BLOCK_NAME, describe=describe, memory=memory)
def pac(p: PacParams, **inputs) -> TableData:
    """Tort modulation index between the phase of a slow band and the amplitude of a fast band."""
    x: SignalData = inputs["in"]
    if x.n_channels == 0 or x.n_samples == 0:
        raise ValueError("The input has no data")
    check_band(x.fs, p.phase_lo, p.phase_hi, f"{BLOCK_NAME}, phase band")
    check_band(x.fs, p.amp_lo, p.amp_hi, f"{BLOCK_NAME}, amplitude band")
    if p.amp_lo < p.phase_hi:
        warn(f"{BLOCK_NAME}: the amplitude band overlaps the phase band — the MI then partly measures the slow "
             f"rhythm itself")
    if p.amp_hi - p.amp_lo < 2 * p.phase_hi:
        warn(f"{BLOCK_NAME}: the amplitude band ({p.amp_hi - p.amp_lo:g} Hz wide) is narrower than twice the phase "
             f"frequency ({2 * p.phase_hi:g} Hz) — coupling is partly filtered out")
    rows, pairs = _rows(x, p)
    pos = {r: i for i, r in enumerate(rows)}
    lowest = [p.phase_lo]
    if p.comodulogram:
        pf = _grid(p.como_phase_from, p.como_phase_to, p.como_phase_step)
        af = _grid(p.como_amp_from, p.como_amp_to, p.como_amp_step)
        pb = [(max(f - p.como_phase_width / 2, 0.01), f + p.como_phase_width / 2) for f in pf]
        ab = [(max(f - p.como_amp_width / 2, 0.01), f + p.como_amp_width / 2) for f in af]
        for lo, hi in pb + ab:
            check_band(x.fs, lo, hi, f"{BLOCK_NAME}, comodulogram band {lo:g}–{hi:g} Hz")
        lowest.append(pb[0][0])
    edge = edge_samples(x.fs, p.phase_lo)              # the main pair: its own edges (turning the comodulogram on
    como_edge = edge_samples(x.fs, min(lowest))       # must not change it); the comodulogram: one edge for all cells
    z_phase, z_amp = _collect(x, rows, [(p.phase_lo, p.phase_hi), (p.amp_lo, p.amp_hi)], edge)
    phase, amp = np.angle(z_phase), np.abs(z_amp)
    rng = np.random.default_rng(p.seed)
    n = len(pairs)
    dists, mis, zs, pvals = np.zeros((n, p.n_bins)), np.zeros(n), np.full(n, np.nan), np.full(n, np.nan)
    for k, (pr, ar) in enumerate(pairs):
        progress(k, n * (2 if p.comodulogram else 1), "channel pairs")
        mis[k], dists[k] = modulation_index(phase[pos[pr]], amp[pos[ar]], p.n_bins)
        if p.surrogates > 0 and np.isfinite(mis[k]):     # no MI (no samples left): no z / p either
            surr = surrogate_mis(phase[pos[pr]], amp[pos[ar]], p.n_bins, p.surrogates, rng)
            sd = surr.std(ddof=1) if len(surr) > 1 else 0.0
            zs[k] = (mis[k] - surr.mean()) / sd if sd > 0 else np.nan
            pvals[k] = (np.sum(surr >= mis[k]) + 1) / (len(surr) + 1)
    como = np.zeros((n, 0, 0))
    use_como = p.comodulogram
    if use_como:
        try:
            zp = _collect(x, rows, pb, como_edge, report=False)
            za = _collect(x, rows, ab, como_edge, report=False)
        except ValueError as e:   # its slowest phase band needs longer clean stretches than the main pair
            if p.rows == PER_FREQ:
                raise ValueError(f"{BLOCK_NAME}, comodulogram: {e} Raise 'Phase from' or use a longer "
                                 f"recording.") from None
            warn(f"{BLOCK_NAME}: the comodulogram was left out ({e})")
            use_como = False
    if use_como:
        como = np.zeros((n, len(pf), len(af)))
        for k, (pr, ar) in enumerate(pairs):
            progress(n + k, 2 * n, "comodulogram")
            for i, z1 in enumerate(zp):
                ph = np.angle(z1[pos[pr]])
                for j, z2 in enumerate(za):
                    como[k, i, j] = modulation_index(ph, np.abs(z2[pos[ar]]), p.n_bins)[0]
    ch = lambda r: x.channels[r]                                                   # noqa: E731
    if p.comodulogram and p.rows == PER_FREQ:
        cols = {"phase_channel": [], "amp_channel": [], "phase_hz": [], "amp_hz": [], "mi": []}
        for k, (pr, ar) in enumerate(pairs):
            for i, f1 in enumerate(pf):
                for j, f2 in enumerate(af):
                    cols["phase_channel"].append(ch(pr))
                    cols["amp_channel"].append(ch(ar))
                    cols["phase_hz"].append(float(f1))
                    cols["amp_hz"].append(float(f2))
                    cols["mi"].append(float(como[k, i, j]))
    else:
        cols = {"phase_channel": [ch(a) for a, _ in pairs], "amp_channel": [ch(b) for _, b in pairs],
                "phase_lo": [p.phase_lo] * n, "phase_hi": [p.phase_hi] * n, "amp_lo": [p.amp_lo] * n,
                "amp_hi": [p.amp_hi] * n, "mi": [float(v) for v in mis],
                "preferred_phase_rad": [round(preferred_phase(d), 5) for d in dists]}
        if p.surrogates > 0:
            cols["mi_z"] = [float(v) for v in zs]
            cols["p_value"] = [float(v) for v in pvals]
    step = {"op": BLOCK_NAME, **to_dict(p), "pairs": n, "samples": int(phase.shape[1])}
    table = TableData.from_columns(cols, ids=[c for c in ("phase_channel", "amp_channel", "phase_hz", "amp_hz")
                                              if c in cols],
                                   info=["phase_lo", "phase_hi", "amp_lo", "amp_hi"],
                                   source=dict(x.source, name=BLOCK_NAME), history=list(x.history) + [step])
    labels = [str(ch(b)) if a == b else f"phase {ch(a)} → amp {ch(b)}" for a, b in pairs]
    view = PacView(labels=labels, dists=dists, mis=mis, z=zs, phase_freqs=pf if use_como else np.zeros(0),
                   amp_freqs=af if use_como else np.zeros(0), como=como)
    return attach_plot(table, view)
