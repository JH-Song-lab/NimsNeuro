"""Reading through MNE-Python: shared by the MNE reader module (EDF, BDF, GDF, BrainVision, FIF, EEGLAB,
Neuroscan) and the Blackrock NSx reader. What is read and how: see nims/modules/reader/mne_formats.py."""
from __future__ import annotations

import os
import re

import numpy as np

from nims.api import EventData, FileArray, SignalData, microvolt_factor, open_file
from nims.modlib.internal.io.reader_common import electrodes_from, source_info
from nims.modlib.internal.io.recording_info import from_mne
from nims.modlib.internal.io.reader_probe import parse_meta, signal_probe

NIMS_PREFIX = "NIMS:"


def open_raw(path: str):
    import mne
    with mne.utils.use_log_level("error"):
        if re.fullmatch(r"ns\d", _fmt(path)):  # read_raw() only maps .ns3
            return mne.io.read_raw_nsx(path, preload=False, verbose="error")
        return mne.io.read_raw(path, preload=False, verbose="error")


FIFF_NAMES = {"NONE": "a.u.", "UNITLESS": "a.u.", "T": "T", "T_M": "T/m", "AM": "A·m", "CEL": "°C", "MOL": "mol",
              "V": "V", "A": "A", "OHM": "Ω", "S": "S", "PA": "Pa", "M": "m", "S_": "s"}


def channel_units(raw) -> list[str]:
    """Each channel's unit as NIMS reads it: "µV" for a voltage (MNE gives V; the file's own unit, kept by MNE for
    EDF / BDF / BrainVision, says when a channel MNE calls a voltage is not one), else the unit's name."""
    from mne.io.constants import FIFF
    orig = getattr(raw, "_orig_units", None) or {}
    dims = {}
    if any(str(u) == "n/a" for u in orig.values()) and type(raw).__name__ in ("RawEDF", "RawBDF", "RawGDF"):
        try:
            from nims.modlib.internal.io.edf_header import edf_dimensions
            dims = edf_dimensions(raw.filenames[0])
        except Exception:
            dims = {}
    out = []
    for name, ch in zip(raw.ch_names, raw.info["chs"]):
        file_unit = str(orig.get(name) or "").strip()
        if file_unit == "n/a":
            file_unit = dims.get(name, "") or "a.u."
        if ch["unit"] == FIFF.FIFF_UNIT_V and (not file_unit or microvolt_factor(file_unit) is not None):
            out.append("µV")
        elif file_unit and microvolt_factor(file_unit) is None:
            out.append(file_unit)
        else:
            text = str(getattr(ch["unit"], "_name", None) or ch["unit"])
            key = re.sub(r".*FIFF_UNIT_", "", text).rstrip(")").strip().upper()
            out.append(FIFF_NAMES.get(key, key.lower() or "a.u."))
    return out


def _layout(raw, stim: bool = False) -> dict:
    """Everything but the samples: channels, scaling, time base, marks (no data read; with `stim`, the stim
    channels are read for their events)."""
    info = raw.info
    meta = parse_meta(info.get("description", "")[len(NIMS_PREFIX):]) \
        if str(info.get("description") or "").startswith(NIMS_PREFIX) else {}
    n_ch = len(raw.ch_names)
    units = channel_units(raw)
    scale = np.array([1e6 if u == "µV" else 1.0 for u in units], np.float64)   # MNE gives voltages in V
    ours = len(meta.get("channels") or []) == n_ch
    ids = list(meta["channels"]) if ours else list(range(1, n_ch + 1))
    names = list(meta.get("channel_names") or []) if ours else list(raw.ch_names)
    bad = [ids[raw.ch_names.index(n)] for n in info["bads"] if n in raw.ch_names]
    ann = raw.annotations
    bad_iv = [[float(o), float(o + d)] for o, d, s in zip(ann.onset, ann.duration, ann.description)
              if str(s).lower().startswith("bad")]
    ann_ch = getattr(ann, "ch_names", None)
    ann_ch = [tuple(c) for c in ann_ch] if ann_ch is not None and len(ann_ch) == len(ann) else [()] * len(ann)
    row_id = dict(zip(raw.ch_names, ids))
    other = [[float(o), float(d), str(s), tuple(c)] for o, d, s, c in
             zip(ann.onset, ann.duration, ann.description, ann_ch) if not str(s).lower().startswith("bad")]
    if type(raw).__name__ == "Raw":  # FIF: MNE wrote non-Latin-1 text as XML character references
        other = [[o, d, _unescape(s), c] for o, d, s, c in other]
    if type(raw).__name__ == "RawBrainVision":  # a marker of 1 point: MNE gives it 1 sample of duration
        other = [[o, 0.0 if d <= 1.0 / float(info["sfreq"]) + 1e-12 else d, s, c] for o, d, s, c in other]
    # one event per annotation, or one per channel for an annotation of some channels (MNE ch_names)
    events = sorted(((o, *_kind_label(raw, s), d, row_id.get(ch, ch)) for o, d, s, chs in other
                     for ch in (chs or (None,))), key=lambda e: (e[0], e[1]))
    events = [(o, label, d, kind, ch) for o, kind, label, d, ch in events]
    if ours and meta.get("events"):
        events = _nims_events(meta["events"], events, raw) or events
    header = dict(meta.get("header") or {})
    header["mne"] = {"reader": type(raw).__name__, "meas_date": str(info.get("meas_date")),
                     "ch_names": list(raw.ch_names),
                     "units": sorted({str(ch["unit"]) for ch in info["chs"]}), "first_samp": int(raw.first_samp)}
    if other:
        header["annotations"] = [[o, d, s] + ([list(c)] if c else []) for o, d, s, c in other[:1000]]
    if meta.get("source"):
        header["original_source"] = meta["source"]
    t0 = float(meta["t0"]) if ours and "t0" in meta else float(raw.first_time)
    electrodes = dict(meta.get("electrodes") or {}) if ours and meta.get("electrodes") else _electrodes(raw, ids)
    if stim and not ours:
        events = sorted(events + stim_events(raw, ids), key=lambda e: (e[0], e[1]))
    recording = dict(from_mne(info), **(meta.get("recording") or {} if ours else {}))  # NIMS's own copy is exact
    unit = str(meta.get("unit") or "µV") if ours else "µV"
    per_channel = dict(meta.get("channel_units") or {}) if ours else \
        {str(i): u for i, u in zip(ids, units) if u != "µV"}
    return dict(n_ch=n_ch, n=int(raw.n_times), fs=float(info["sfreq"]), t0=t0, scale=scale, ids=ids, names=names,
                recording=recording, unit=unit, channel_units=per_channel,
                electrodes=electrodes,
                bad=bad, bad_iv=bad_iv, header=header, history=list(meta.get("history") or []) if ours else [],
                events=EventData([e[0] for e in events], labels=[e[1] for e in events],
                                 durations=[e[2] for e in events], kinds=[e[3] for e in events],
                                 channels=[e[4] for e in events]))


def _kind_label(raw, text: str) -> tuple[str, str]:
    """(kind, label) of an annotation: BrainVision writes "<marker type>/<description>" ("Stimulus/S 21",
    "New Segment/"); other formats have the label only."""
    if type(raw).__name__ == "RawBrainVision" and "/" in text:
        kind, label = text.split("/", 1)
        return kind.strip(), label.strip() or kind.strip()
    return "", text


def stim_events(raw, ids: list) -> list[tuple]:
    """(time, label, duration, kind, channel) of the steps on the file's stim (trigger) channels: one event each
    time a stim channel changes to a non-zero value, label = that value, kind = the channel's name. Reads only
    the stim channels; never raises."""
    import mne
    out = []
    try:
        types = raw.get_channel_types()
    except Exception:
        return out
    fs = float(raw.info["sfreq"])
    for name, t in zip(raw.ch_names, types):
        if t != "stim":
            continue
        try:
            found = mne.find_events(raw, stim_channel=name, shortest_event=1, consecutive=True, verbose="error")
        except Exception:
            continue
        out += [(float(k) / fs, str(int(v)), 0.0, name, None) for k, _, v in found]
    return out


def _electrodes(raw, ids: list) -> dict:
    """SignalData.electrodes: channel type (eeg, eog, ecg, stim …), unit (µV once scaled) and, when a montage gives
    them, the electrode positions on the head (mm, frame "head")."""
    try:
        types = raw.get_channel_types()
        units = ["uV" if u == "µV" else u for u in channel_units(raw)]
        locs = [np.asarray(ch["loc"][:3], float) for ch in raw.info["chs"]]
        has = [bool(np.all(np.isfinite(p)) and np.any(p != 0)) for p in locs]
        pos = [p * 1000 if h else [None, None, None] for p, h in zip(locs, has)]
        return electrodes_from(ids, type=types, unit=units, x=[p[0] for p in pos], y=[p[1] for p in pos],
                               z=[p[2] for p in pos], frame="head" if any(has) else None)
    except Exception:
        return {}


def _unescape(text: str) -> str:
    return re.sub(r"&#(\d+);", lambda m: chr(int(m.group(1))) if int(m.group(1)) < 0x110000 else m.group(0), text)


def _nims_events(saved, found: list, raw) -> list | None:
    """Exact events (time, label, duration, kind, channel) from the NIMS JSON of a FIF file, if the file's
    annotations still match them (same count, labels and float32 onsets for the events inside the recording);
    else None. Older files saved [time, label] only."""
    from nims.modlib.internal.io.writer_meta import not_bad
    try:
        saved = sorted(((float(e[0]), str(e[1]), float(e[2]) if len(e) > 2 else 0.0,
                         str(e[3]) if len(e) > 3 else "", e[4] if len(e) > 4 else None) for e in saved),
                       key=lambda e: (e[0], e[1]))
    except (TypeError, ValueError, IndexError):
        return None
    t_first, end = float(raw.first_time), raw.n_times / float(raw.info["sfreq"])
    tol = 1e-6
    inside = [e for e in saved if -tol <= e[0] - t_first <= end + tol]
    if len(inside) != len(found):
        return None
    t_in = np.array([e[0] for e in inside])
    t_found = np.array([e[0] for e in found])
    if len(t_in) and np.max(np.abs(t_in - t_found)) > tol + 4 * np.spacing(np.float32(np.max(np.abs(t_in)))):
        return None
    if sorted(not_bad(e[1], "", []) for e in inside) != sorted(e[1] for e in found):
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
    extra = {"events": lay["events"].n_events} if lay["events"].n_events else {}
    return signal_probe(fmt or _fmt(path), lay["n_ch"], lay["n"], lay["fs"], lay["header"],
                        bad_intervals=lay["bad_iv"], bad_channels=lay["bad"], **extra)


def mne_read(path: str, fmt: str | None = None) -> SignalData:
    """The file's signal, its samples left in the file (read in parts when used; the reader registry reads it at
    once when it fits in memory), with the stim channels' steps as events."""
    return mne_lazy(path, fmt, stim=True)


def mne_read_part(path: str, rows, start: int, stop: int, scale) -> np.ndarray:
    """Samples start..stop of a file MNE opens, in µV, (channels, samples) float32 (rows: None = all)."""
    raw = open_file(path, open_raw)
    picks = None if rows is None else np.asarray(rows, int)
    k = np.asarray(scale, np.float64) if picks is None else np.asarray(scale, np.float64)[picks]
    return (raw.get_data(picks=picks, start=start, stop=stop) * k[:, None]).astype(np.float32)


def mne_lazy(path: str, fmt: str | None = None, events=None, stim: bool = False) -> SignalData:
    """The samples stay in the file (read in parts when used). `events`: given (else the file's annotations, and
    with `stim` the stim channels' steps)."""
    raw = open_file(path, open_raw)
    lay = _layout(raw, stim=stim)
    data = FileArray(path, mne_read_part, shape=(lay["n_ch"], lay["n"]), args={"scale": lay["scale"]})
    return SignalData(data=data, fs=lay["fs"], t0=lay["t0"], channels=lay["ids"], channel_names=lay["names"],
                      electrodes=lay["electrodes"], header=lay["header"], source=source_info(path, fmt or _fmt(path)),
                      history=lay["history"], bad_intervals=lay["bad_iv"], bad_channels=lay["bad"],
                      recording=lay["recording"], events=lay["events"] if events is None else events,
                      unit=lay["unit"], channel_units=lay["channel_units"])


def _fmt(path: str) -> str:
    return os.path.splitext(path)[1].lstrip(".").lower()
