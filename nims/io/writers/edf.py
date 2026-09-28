"""Writer: EDF+ (.edf), written natively (mne.export needs the optional edfio package).

16-bit samples scaled per channel between its min and max (physical unit uV), so the round trip
error is at most half a step (range / 65535 / 2). Bad intervals become EDF+ annotations
"BAD_artifact" (MNE treats BAD_* as bad segments). Not stored: t0 (the file starts at 0 s and
annotations are shifted accordingly), channel ids (labels only, 16 characters), bad channels,
history. The last data record is zero-padded to a whole record (records are 1 s when fs is an integer).
"""
from __future__ import annotations

import math

import numpy as np

from nims.data import SignalData

from . import writer
from ._meta import unique_names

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
    return (s + "\x14" + text + "\x14\x00").encode("latin-1")


@writer("EDF+", extension="edf", data_types=(SignalData,), description="European Data Format EDF+ (.edf, 16 bit)")
def write_edf(obj: SignalData, path: str):
    data = np.asarray(obj.data)
    n_ch, n = data.shape
    if n == 0:
        raise ValueError("EDF: the signal is empty.")
    spr, dur = _record(obj.fs)
    n_rec = -(-n // spr)
    # per-channel physical range (text as written, used for the scaling too)
    lo, hi = np.nanmin(data, axis=1), np.nanmax(data, axis=1)
    pmin, pmax = [], []
    for a, b in zip(lo, hi):
        a, b = min(float(a), 0.0), max(float(b), 0.0)
        if b - a <= 0:
            a, b = -1.0, 1.0
        pmin.append(float(_num(a, up=False)))
        pmax.append(float(_num(b, up=True)))
    pmin, pmax = np.array(pmin), np.array(pmax)
    scale = (DMAX - DMIN) / (pmax - pmin)

    # annotations: record time-keeping TAL + BAD_artifact TALs spread over the records
    tals = [_tal(a - obj.t0, "BAD_artifact", b - a) for a, b in obj.bad_intervals]
    per_rec = -(-len(tals) // n_rec) if tals else 0
    blocks = [_tal(r * dur) + b"".join(tals[r * per_rec:(r + 1) * per_rec]) for r in range(n_rec)]
    ann_samples = max(-(-len(b) // 2) for b in blocks)
    ann_samples += ann_samples % 2 == 1  # keep it even, harmless

    labels = unique_names(obj)
    ns = n_ch + 1
    hdr = b"".join([
        _field("0", 8), _field("X X X X", 80), _field("Startdate X X X NIMS", 80),
        _field("01.01.85", 8), _field("00.00.00", 8), _field(256 * (ns + 1), 8), _field("EDF+C", 44),
        _field(n_rec, 8), _field(_num(dur, up=False), 8), _field(ns, 4),
    ])
    sig = [
        [_field(lb, 16) for lb in labels] + [_field("EDF Annotations", 16)],
        [_field("", 80)] * ns,
        [_field("uV", 8)] * n_ch + [_field("", 8)],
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
    with open(path, "wb") as fh:
        fh.write(hdr)
        for r in range(n_rec):
            a, b = r * spr, min((r + 1) * spr, n)
            chunk = np.empty((n_ch, spr), "<i2")
            chunk[:] = zero[:, None]
            dig = np.round((np.asarray(data[:, a:b], float) - pmin[:, None]) * scale[:, None] + DMIN)
            chunk[:, :b - a] = np.clip(dig, DMIN, DMAX)
            fh.write(chunk.tobytes())
            fh.write(blocks[r].ljust(ann_samples * 2, b"\x00"))
