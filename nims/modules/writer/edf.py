"""Writer: EDF+ (.edf), written natively (mne.export needs the optional edfio package).

16-bit samples scaled per channel between its min and max (physical unit: the channel's unit, uV for µV), so the round trip
error is at most half a step (range / 65535 / 2). Bad intervals become EDF+ annotations
"BAD_artifact" (MNE treats BAD_* as bad segments). Recording events (SignalData.events) become EDF+
annotations (TALs) with the label as text and onset = event - t0 (seconds from the file start, 1 µs
resolution, as MNE reads it), spread evenly over the data records (the annotation channel grows as needed); MNE, EDFbrowser and the NIMS EDF reader read them as events.
Event caveats: annotation text is UTF-8 (EDF+ standard; Korean labels round-trip through MNE / NIMS);
control characters (NUL, 0x14, 0x15, line breaks) become spaces; an empty label is saved as "event"
(an empty annotation text means "no annotation" in EDF+); labels starting with "BAD" are saved as
"event BAD…"; events before the start or after the end of the file are not stored (readers drop them).
A warning is shown for each of these cases.
Events keep their duration; their kind and channel have no place in EDF+ and are not stored (warning).
Not stored: t0 (the file starts at 0 s and annotations/events are shifted accordingly), channel ids
(labels only, 16 characters), bad channels, history. The last data record is zero-padded to a whole
record (records are 1 s when fs is an integer).
"""
from __future__ import annotations

import math

import numpy as np

from nims.api import SignalData, warn, writer
from nims.modlib.internal.io.writer_meta import not_bad, recording_events, unique_names, warn_renamed

DMIN, DMAX = -32768, 32767


def _field(value, width: int) -> bytes:
    return str(value).encode("ascii", "replace")[:width].ljust(width, b" ")


def _num(x: float, up: bool) -> str:
    """Shortest text of at most 8 characters that is >= x (up) or <= x (down)."""
    for dec in range(6, -1, -1):
        q = 10 ** dec
        v = (math.ceil(x * q) if up else math.floor(x * q)) / q
        s = f"{v:.{dec}f}".rstrip("0").rstrip(".") if dec else f"{v:.0f}"
        if len(s) <= 8:
            return s
    raise ValueError(f"EDF: value {x:g} does not fit the 8-character header field.")


def _record(fs: float) -> tuple[int, float]:
    """(samples per record, record duration s) with an integer sample count."""
    for dur in (1, 2, 4, 5, 8, 10, 16, 20, 25, 32, 50, 64, 100):
        spr = fs * dur
        if abs(spr - round(spr)) < 1e-6 and round(spr) > 0:
            return int(round(spr)), float(dur)
    spr = max(1, int(round(fs)))
    return spr, spr / fs


def _tal(onset: float, text: str = "", duration: float | None = None) -> bytes:
    """EDF+ time-stamped annotation list; without text it is a record's time-keeping TAL."""
    def num(v):
        return f"{v:.6f}".rstrip("0").rstrip(".")
    s = ("+" if onset >= 0 else "-") + num(abs(onset))
    if duration is not None:
        s += "\x15" + num(duration)
    return (s + "\x14" + text + "\x14\x00").encode("utf-8")  # EDF+: annotation text is UTF-8


_CONTROL = str.maketrans({c: " " for c in "\x00\x14\x15\n\r"})


def _event_tals(obj: SignalData, end: float) -> list[tuple[float, bytes]]:
    """(onset from the file start, TAL) of the recording events inside [0, end] s (see module docstring)."""
    ev = recording_events(obj, "EDF+")
    if not ev.n_events:
        return []
    lost = [what for what, there in (("kinds", any(ev.kind_names)), ("channels", ev.n_channel_events)) if there]
    if lost:
        warn(f"EDF+: the events' {' and '.join(lost)} were not stored (EDF+ annotations hold a time, a duration "
             f"and a text only). NIMS .npz, MATLAB, NWB, FIF, .dat and CSV keep them.")
    labels, durations = ev.labels, ev.durations
    rel = ev.times - float(obj.t0)
    inside = (rel >= 0) & (rel <= end)  # MNE (and so NIMS) drops annotations outside the file
    if not inside.all():
        warn(f"EDF+: {int((~inside).sum())} event(s) outside the recording were not stored.")
    renamed, empty, changed, out = [], 0, 0, []
    for i in np.flatnonzero(inside):
        t, label, d = float(rel[i]), labels[i], float(durations[i])
        text = label.translate(_CONTROL)
        changed += text != label
        if not text:
            text, empty = "event", empty + 1
        out.append((t, _tal(t, not_bad(text, "EDF+", renamed), d if d > 0 else None)))
    if empty:
        warn(f'EDF+: {empty} event(s) without a label were saved as "event" (EDF+ cannot hold an empty annotation).')
    if changed:
        warn(f"EDF+: control characters in {changed} event label(s) were replaced by spaces.")
    warn_renamed(renamed, "EDF+")
    return out


def _labels16(names: list[str]) -> list[str]:
    """Channel labels as EDF's 16 ASCII characters, still different from each other (long names that share their
    first 16 characters get "~1", "~2" …; a reader matching labels, e.g. for units, needs them unique)."""
    out, seen, cut = [], set(), 0
    for name in names:
        text = str(name).encode("ascii", "replace").decode("ascii")
        lb, k = text[:16], 1
        cut += len(text) > 16
        while lb in seen:
            tag = f"~{k}"
            lb, k = text[:16 - len(tag)] + tag, k + 1
        seen.add(lb)
        out.append(lb)
    if cut:
        warn(f"EDF+: {cut} channel name(s) longer than 16 characters were shortened (EDF's limit).")
    return out


def _edf_unit(unit: str) -> str:
    """A channel's unit as EDF's 8 ASCII characters ("µV" -> "uV")."""
    text = str(unit).replace("µ", "u").replace("μ", "u").replace("²", "^2")
    return text.encode("ascii", "replace").decode("ascii")[:8]


@writer("EDF+", extension="edf", data_types=(SignalData,), description="European Data Format EDF+ (.edf, 16 bit)")
def write_edf(obj: SignalData, path: str):
    data = np.asarray(obj.data)
    n_ch, n = data.shape
    if n == 0:
        raise ValueError("EDF: the signal is empty.")
    spr, dur = _record(obj.fs)
    n_rec = -(-n // spr)
    # per-channel physical range (text as written, used for the scaling too)
    # the range of the numbers only: one ±inf (written as 0 below) must not squeeze the rest into ±1
    lo, hi = np.full(n_ch, np.nan), np.full(n_ch, np.nan)
    for i in range(n_ch):
        row = np.asarray(data[i], float)
        row = row[np.isfinite(row)]
        if row.size:
            lo[i], hi[i] = row.min(), row.max()
    pmin, pmax = [], []
    for a, b in zip(lo, hi):
        a, b = min(float(a), 0.0), max(float(b), 0.0)
        if not (math.isfinite(a) and math.isfinite(b)) or b - a <= 0:   # flat, or no number at all (all NaN)
            a, b = -1.0, 1.0
        pmin.append(float(_num(a, up=False)))
        pmax.append(float(_num(b, up=True)))
    pmin, pmax = np.array(pmin), np.array(pmax)
    scale = (DMAX - DMIN) / (pmax - pmin)

    # annotations: record time-keeping TAL + BAD_artifact and event TALs (by onset) spread over the records
    tals = [(a - obj.t0, _tal(a - obj.t0, "BAD_artifact", b - a)) for a, b in obj.bad_intervals]
    tals = [b for _, b in sorted(tals + _event_tals(obj, n_rec * dur), key=lambda ob: ob[0])]
    per_rec = -(-len(tals) // n_rec) if tals else 0
    blocks = [_tal(r * dur) + b"".join(tals[r * per_rec:(r + 1) * per_rec]) for r in range(n_rec)]
    ann_samples = max(-(-len(b) // 2) for b in blocks)
    ann_samples += ann_samples % 2 == 1  # keep it even, harmless

    labels = _labels16(unique_names(obj))
    ns = n_ch + 1
    hdr = b"".join([
        _field("0", 8), _field("X X X X", 80), _field("Startdate X X X NIMS", 80),
        _field("01.01.85", 8), _field("00.00.00", 8), _field(256 * (ns + 1), 8), _field("EDF+C", 44),
        _field(n_rec, 8), _field(_num(dur, up=False), 8), _field(ns, 4),
    ])
    sig = [
        [_field(lb, 16) for lb in labels] + [_field("EDF Annotations", 16)],
        [_field("", 80)] * ns,
        [_field(_edf_unit(u), 8) for u in obj.units()] + [_field("", 8)],
        [_field(_num(v, up=False), 8) for v in pmin] + [_field("-1", 8)],
        [_field(_num(v, up=True), 8) for v in pmax] + [_field("1", 8)],
        [_field(DMIN, 8)] * ns,
        [_field(DMAX, 8)] * ns,
        [_field("", 80)] * ns,
        [_field(spr, 8)] * n_ch + [_field(ann_samples, 8)],
        [_field("", 32)] * ns,
    ]
    hdr += b"".join(b"".join(col) for col in sig)
    assert len(hdr) == 256 * (ns + 1)

    zero = np.clip(np.round((0.0 - pmin) * scale + DMIN), DMIN, DMAX).astype("<i2")
    not_numbers = 0
    with open(path, "wb") as fh:
        fh.write(hdr)
        for r in range(n_rec):
            a, b = r * spr, min((r + 1) * spr, n)
            chunk = np.empty((n_ch, spr), "<i2")
            chunk[:] = zero[:, None]
            dig = np.round((np.asarray(data[:, a:b], float) - pmin[:, None]) * scale[:, None] + DMIN)
            bad = ~np.isfinite(dig)
            if bad.any():   # EDF has no NaN / inf: written as 0 (said below)
                not_numbers += int(bad.sum())
                dig = np.where(bad, zero[:, None], dig)
            chunk[:, :b - a] = np.clip(dig, DMIN, DMAX)
            fh.write(chunk.tobytes())
            fh.write(blocks[r].ljust(ann_samples * 2, b"\x00"))
    if not_numbers:
        warn(f"EDF+: {not_numbers} sample(s) that are not numbers (NaN / inf) were written as 0 (EDF cannot store "
             f"them).")
