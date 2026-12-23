"""Readers E: what a file says about the recording as a whole, as ChannelData.recording (see
nims/framework/datatype/channel_data.py): start (wall clock, ISO 8601), subject, the recorder's filters, device,
session. Only what the file has; nothing here ever stops a file from loading.

Personal names of a patient (EDF / MNE subject_info first / middle / last name) are not read: the recording's
subject id is enough to tell recordings apart, and names would travel with every export.
"""
from __future__ import annotations

import datetime as dt

import numpy as np

SEX = {0: "unknown", 1: "male", 2: "female"}          # MNE subject_info["sex"]
NOTCH_MODES = {1: 50.0, 2: 60.0}                      # Intan notch_filter_mode
PERSONAL = ("first_name", "middle_name", "last_name")


def clean(d: dict) -> dict:
    """The dict without empty values (None, "", empty dicts / lists), numpy scalars as Python values."""
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            v = clean(v)
        elif isinstance(v, np.generic):
            v = v.item()
        elif isinstance(v, bytes):
            v = v.decode("utf-8", "replace")
        if v is None or v == "" or v == {} or v == [] or (isinstance(v, float) and not np.isfinite(v)):
            continue
        out[k] = v
    return out


def iso(t) -> str | None:
    """ISO 8601 text of a date / datetime (None for nothing, or for an unset clock before 1980)."""
    if t is None:
        return None
    if isinstance(t, (bytes, np.bytes_)):
        t = t.decode()
    if isinstance(t, str):
        return t.strip() or None
    if isinstance(t, tuple) and t:  # MNE's old (seconds, microseconds)
        t = dt.datetime.fromtimestamp(float(t[0]) + float(t[1] if len(t) > 1 else 0) * 1e-6, dt.timezone.utc)
    if isinstance(t, (dt.datetime, dt.date)):
        if t.year < 1980:
            return None
        return t.isoformat()
    return str(t)


def _hz(v) -> float | None:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return round(v, 6) if np.isfinite(v) else None


# --- MNE --------------------------------------------------------------------------------------------------
def from_mne(info) -> dict:
    """From an MNE Info: meas_date, subject_info (no names), highpass / lowpass when the file sets them, device_info,
    experimenter."""
    out = {}
    try:
        out["start"] = iso(info.get("meas_date"))
        subj = info.get("subject_info") or {}
        s = {k: v for k, v in dict(subj).items() if k not in PERSONAL}
        if "his_id" in s:
            s["id"] = s.pop("his_id")
        if "sex" in s:
            s["sex"] = SEX.get(int(s["sex"]), str(s["sex"]))
        if "birthday" in s:
            s["birthday"] = iso(s["birthday"])
        if "hand" in s:
            s["hand"] = {1: "right", 2: "left", 3: "ambidextrous"}.get(int(s["hand"]), str(s["hand"]))
        out["subject"] = {k: v for k, v in s.items() if k != "id" or v}
        fs = float(info["sfreq"])
        hp, lp = _hz(info.get("highpass")), _hz(info.get("lowpass"))
        out["filters"] = {"highpass_hz": hp if hp else None,
                          "lowpass_hz": lp if lp and lp < fs / 2 - 1e-6 else None}
        dev = info.get("device_info") or {}
        out["device"] = {"name": dev.get("model") or dev.get("type"), "description": dev.get("site"),
                         "serial": dev.get("serial")}
        out["session"] = {"experimenter": info.get("experimenter")}
    except Exception:
        pass
    return clean(out)


# --- NWB (h5py) ---------------------------------------------------------------------------------------------
def _text(v):
    if isinstance(v, np.ndarray):
        v = v.tolist() if v.shape else v.item()
    if isinstance(v, bytes):
        v = v.decode("utf-8", "replace")
    if isinstance(v, list):
        v = ", ".join(str(_text(x)) for x in v)
    return v


def _get(g, key):
    try:
        return _text(g[key][()]) if key in g else None
    except Exception:
        return None


def from_nwb(f, series_path: str | None = None) -> dict:
    """From an NWB file: session_start_time, /general/subject, the first device, the session's description, id,
    experimenter, institution, lab and experiment, and the series' "filtering" text."""
    out = {}
    try:
        out["start"] = iso(_get(f, "session_start_time"))
        g = f["general"] if "general" in f else {}
        if "subject" in g:
            sg = g["subject"]
            out["subject"] = {"id": _get(sg, "subject_id"), "species": _get(sg, "species"), "sex": _get(sg, "sex"),
                              "age": _get(sg, "age"), "birthday": _get(sg, "date_of_birth"),
                              "weight": _get(sg, "weight"), "genotype": _get(sg, "genotype"),
                              "strain": _get(sg, "strain"), "description": _get(sg, "description")}
        if "devices" in g and len(g["devices"]):
            name = sorted(g["devices"].keys())[0]
            a = g["devices"][name].attrs
            out["device"] = {"name": name, "description": _text(a.get("description")),
                             "manufacturer": _text(a.get("manufacturer"))}
        out["session"] = {"description": _get(f, "session_description"), "id": _get(g, "session_id"),
                          "experimenter": _get(g, "experimenter"), "institution": _get(g, "institution"),
                          "lab": _get(g, "lab"), "experiment": _get(g, "experiment_description")}
        if series_path and series_path in f:
            out["filters"] = {"description": _get(f[series_path], "filtering")}
    except Exception:
        pass
    return clean(out)


# --- Intan --------------------------------------------------------------------------------------------------
def from_intan(h: dict, device: str) -> dict:
    """From an Intan RHS / RHD header (the reader's dict or neo's _global_info): the amplifier bandwidth, DSP
    offset removal and notch filter actually set."""
    try:
        f = {"highpass_hz": _hz(h.get("actual_lower_bandwidth")), "lowpass_hz": _hz(h.get("actual_upper_bandwidth")),
             "dsp_cutoff_hz": _hz(h.get("actual_dsp_cutoff_frequency")) if h.get("dsp_enabled") else None,
             "notch_hz": NOTCH_MODES.get(int(h.get("notch_filter_mode") or 0))}
        return clean({"filters": f, "device": {"name": device, "manufacturer": "Intan Technologies"}})
    except Exception:
        return {}


# --- neo / TDT ----------------------------------------------------------------------------------------------
def from_neo(r) -> dict:
    """The recording date neo found (block / segment rec_datetime)."""
    try:
        blk = r.raw_annotations["blocks"][0]
        t = blk.get("rec_datetime") or blk["segments"][0].get("rec_datetime")
        return clean({"start": iso(t)})
    except Exception:
        return {}


def from_tdt(info) -> dict:
    """From a tdt block's info: start date, subject, user, experiment."""
    try:
        get = (lambda k: info[k] if k in info.keys() else None)
        return clean({"start": iso(get("start_date")), "subject": {"id": get("subject")},
                      "session": {"experimenter": get("user"), "experiment": get("experiment")}})
    except Exception:
        return {}


def share_recording(value):
    """A reader's {port: data}: every output gets the main output's recording info (they are one recording)."""
    if not isinstance(value, dict) or not value:
        return value
    main = getattr(next(iter(value.values())), "recording", None)
    if main:
        for v in value.values():
            if hasattr(v, "recording") and not v.recording:
                v.recording = dict(main)
    return value
