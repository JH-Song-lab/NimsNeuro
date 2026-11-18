"""Readers: formats MNE-Python opens — EDF/EDF+, BDF, GDF, BrainVision (.vhdr), FIF, EEGLAB (.set),
Neuroscan (.cnt). Needs mne.

Voltage channels are converted from V to µV (other units are kept as they are, see header
"units"). t0 = raw.first_time; annotations starting with "BAD" become bad intervals, every other
annotation becomes a recording event (SignalData.event_times / event_labels, label = the annotation
text; the Events block's "From recording" source turns them into events), info["bads"] become bad
channels. FIF files written by NIMS also restore channel ids, history and the exact events (float64
times, original labels, events outside the recording) from the JSON in info["description"] while the
annotations still match it; "&#NNNN;" escapes MNE writes for non-Latin-1 FIF annotation text are
decoded. EDF+ annotation text is read as UTF-8 (the EDF+ standard). The probe
opens the file with preload=False (header only); EDF/BDF headers are parsed directly because MNE
scans all data records for EDF+ annotations when opening.
"""
from __future__ import annotations

import os
import re

import numpy as np

from nims.framework.core.registry import reader
from nims.framework.datatype import SignalData

from nims.modlib.internal.io.reader_common import source_info
from nims.modlib.internal.io.reader_probe import parse_meta, signal_probe

NIMS_PREFIX = "NIMS:"
FORMATS = [  # (reader name, extensions, description)
    ("EDF", ["edf"], "European Data Format EDF/EDF+ (.edf)"),
    ("BDF", ["bdf"], "BioSemi BDF (.bdf)"),
    ("GDF", ["gdf"], "General Data Format (.gdf)"),
    ("BrainVision", ["vhdr"], "BrainVision (.vhdr + .eeg + .vmrk)"),
    ("MNE FIF", ["fif"], "MNE-Python / Neuromag FIF (.fif)"),
    ("EEGLAB", ["set"], "EEGLAB dataset (.set)"),
    ("Neuroscan CNT", ["cnt"], "Neuroscan continuous (.cnt)"),
]


def open_raw(path: str):
    import mne
    with mne.utils.use_log_level("error"):
        if re.fullmatch(r"ns\d", _fmt(path)):  # read_raw() only maps .ns3
            return mne.io.read_raw_nsx(path, preload=False, verbose="error")
        return mne.io.read_raw(path, preload=False, verbose="error")


def _layout(raw) -> dict:
    """Everything but the samples: channels, scaling, time base, marks (no data read)."""
    from mne.io.constants import FIFF
    info = raw.info
    meta = parse_meta(info.get("description", "")[len(NIMS_PREFIX):]) \
        if str(info.get("description") or "").startswith(NIMS_PREFIX) else {}
    n_ch = len(raw.ch_names)
    scale = np.array([1e6 if ch["unit"] == FIFF.FIFF_UNIT_V else 1.0 for ch in info["chs"]], np.float64)
    ours = len(meta.get("channels") or []) == n_ch
    ids = list(meta["channels"]) if ours else list(range(1, n_ch + 1))
    names = list(meta.get("channel_names") or []) if ours else list(raw.ch_names)
    bad = [ids[raw.ch_names.index(n)] for n in info["bads"] if n in raw.ch_names]
    ann = raw.annotations
    bad_iv = [[float(o), float(o + d)] for o, d, s in zip(ann.onset, ann.duration, ann.description)
              if str(s).lower().startswith("bad")]
    other = [[float(o), float(d), str(s)] for o, d, s in zip(ann.onset, ann.duration, ann.description)
             if not str(s).lower().startswith("bad")]
    if type(raw).__name__ == "Raw":  # FIF: MNE wrote non-Latin-1 text as XML character references
        other = [[o, d, _unescape(s)] for o, d, s in other]
    events = sorted((float(o), str(s)) for o, _, s in other)
    if ours and meta.get("events"):
        events = _nims_events(meta["events"], events, raw) or events
    header = dict(meta.get("header") or {})
    header["mne"] = {"reader": type(raw).__name__, "meas_date": str(info.get("meas_date")),
                     "ch_names": list(raw.ch_names),
                     "units": sorted({str(ch["unit"]) for ch in info["chs"]}), "first_samp": int(raw.first_samp)}
    if other:
        header["annotations"] = other[:1000]
    if meta.get("source"):
        header["original_source"] = meta["source"]
    t0 = float(meta["t0"]) if ours and "t0" in meta else float(raw.first_time)
    return dict(n_ch=n_ch, n=int(raw.n_times), fs=float(info["sfreq"]), t0=t0, scale=scale, ids=ids, names=names,
                bad=bad, bad_iv=bad_iv, header=header, history=list(meta.get("history") or []) if ours else [],
                event_times=[t for t, _ in events], event_labels=[s for _, s in events])


def _unescape(text: str) -> str:
    return re.sub(r"&#(\d+);", lambda m: chr(int(m.group(1))) if int(m.group(1)) < 0x110000 else m.group(0), text)


def _nims_events(saved, found: list, raw) -> list | None:
    """Exact events from the NIMS JSON of a FIF file, if the file's annotations still match them
    (same count, labels and float32 onsets for the events inside the recording); else None."""
    from nims.modlib.internal.io.writer_meta import not_bad
    try:
        saved = sorted((float(t), str(s)) for t, s in saved)
    except (TypeError, ValueError):
        return None
    t_first, end = float(raw.first_time), raw.n_times / float(raw.info["sfreq"])
    tol = 1e-6
    inside = [(t, s) for t, s in saved if -tol <= t - t_first <= end + tol]
    if len(inside) != len(found):
        return None
    t_in = np.array([t for t, _ in inside])
    t_found = np.array([t for t, _ in found])
    if len(t_in) and np.max(np.abs(t_in - t_found)) > tol + 4 * np.spacing(np.float32(np.max(np.abs(t_in)))):
        return None
    if sorted(not_bad(s, "", []) for _, s in inside) != sorted(s for _, s in found):
        return None
    return saved


def edf_probe(path: str, fmt: str | None = None) -> dict:
    from nims.modlib.internal.io.edf_header import read_edf_header
    h = read_edf_header(path)
    header = {"edf": {k: h[k] for k in ("labels", "n_records", "record_s", "edf_plus", "annotations_scanned")}}
    if h["annotations"]:
        header["annotations"] = h["annotations"]
    extra = {"events": h["n_annotations"]} if h["n_annotations"] else {}
    return signal_probe(fmt or _fmt(path), h["n_channels"], h["n_samples"], h["fs"], header,
                        bad_intervals=h["bad_intervals"], **extra)


def mne_probe(path: str, fmt: str | None = None) -> dict:
    if _fmt(path) in ("edf", "bdf"):
        return edf_probe(path, fmt)
    raw = open_raw(path)
    lay = _layout(raw)
    extra = {"events": len(lay["event_times"])} if lay["event_times"] else {}
    return signal_probe(fmt or _fmt(path), lay["n_ch"], lay["n"], lay["fs"], lay["header"],
                        bad_intervals=lay["bad_iv"], bad_channels=lay["bad"], **extra)


def mne_read(path: str, fmt: str | None = None) -> SignalData:
    raw = open_raw(path)
    lay = _layout(raw)
    n, n_ch = lay["n"], lay["n_ch"]
    data = np.empty((n_ch, n), np.float32)
    step = max(1, 2 ** 23 // max(1, n_ch))
    for a in range(0, n, step):
        b = min(n, a + step)
        data[:, a:b] = raw.get_data(start=a, stop=b) * lay["scale"][:, None]
    return SignalData(data=data, fs=lay["fs"], t0=lay["t0"], channels=lay["ids"], channel_names=lay["names"],
                      header=lay["header"], source=source_info(path, fmt or _fmt(path)), history=lay["history"],
                      bad_intervals=lay["bad_iv"], bad_channels=lay["bad"],
                      event_times=np.asarray(lay["event_times"], np.float64), event_labels=lay["event_labels"])


def _fmt(path: str) -> str:
    return os.path.splitext(path)[1].lstrip(".").lower()


for _name, _exts, _desc in FORMATS:
    reader(_name, extensions=_exts, description=_desc, probe=mne_probe)(mne_read)
