"""Recording events (SignalData.events) survive Save -> Load in every writer that can
hold them: NWB (AnnotationSeries), FIF (MNE annotations + exact JSON), EDF+ (TAL annotations), MATLAB,
Binary .dat (JSON sidecar), CSV (events sidecar) and NIMS .npz; the Events block's "From recording"
source sees them after the round trip."""
import json
import os
import tempfile

import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS, find_reader
from nims.framework.core.warnings import collect
from nims.framework.datatype import EventData, SignalData
from nims.framework.io.writer_registry import write

load_plugins()
TMP = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed at exit
FS = 1000.0
T0 = 2.5
# unsorted, a duplicate time, a label with a space, Korean, empty, CSV-hostile characters
TIMES = [3.1234567891, 2.6, 2.6, 4.0, 5.5, 7.0, 6.25]
LABELS = ["stim ch5", "DIN1", "자극", "", "DIN1", 'cue, "left"', "tone"]


def make(times=TIMES, labels=LABELS, t0=T0, n=5000, **kw) -> SignalData:
    rng = np.random.default_rng(0)
    return SignalData(data=(rng.normal(size=(2, n)) * 50).astype(np.float32), fs=FS, t0=t0, channels=[1, 2],
                      channel_names=["a", "b"], events=EventData(np.asarray(times, float), labels=list(labels)),
                      bad_intervals=[[3.0, 3.5]], **kw)


_count = [0]


def roundtrip(x, ext, **options):
    """(read-back object, warnings, path)."""
    _count[0] += 1
    folder = os.path.join(TMP.name, f"r{_count[0]}")
    with collect() as w:
        p = write(x, os.path.join(folder, f"rec.{ext}"), **options)
    spec = find_reader(p)
    y = spec.func(p)
    if ext != "rhs":  # the Intan probe does not scan the digital-input samples, so it cannot count events
        info = spec.probe(p)
        assert info["summary"].get("events") == y.summary().get("events"), (info["summary"], y.summary())
    return y, w.messages, p


def pairs(times, labels, shift=0.0):
    return sorted((round(float(t) + shift, 9), str(s)) for t, s in zip(times, labels))


def assert_events(y, times=TIMES, labels=LABELS, shift=0.0, atol=1e-12):
    got = sorted(zip(np.asarray(y.events.times, float), y.events.labels), key=lambda p: (p[0], p[1]))
    want = sorted(((float(t) + shift, str(s)) for t, s in zip(times, labels)), key=lambda p: (p[0], p[1]))
    assert len(got) == len(want), (got, want)
    assert [s for _, s in got] == [s for _, s in want], (got, want)
    np.testing.assert_allclose([t for t, _ in got], [t for t, _ in want], atol=atol, rtol=0)


def run_events(y, **params):
    spec = PROCESSORS["Events"]
    return spec.run(spec.params_cls(source="From recording", **params), {"in": y})["out"]


# --- NWB ---------------------------------------------------------------------------------------------
def test_nwb_events_table():
    x = make(times=TIMES + [1.0, 9.0], labels=LABELS + ["before", "after"])  # outside the data: kept
    y, warnings, p = roundtrip(x, "nwb")
    assert not warnings, warnings
    assert y.t0 == T0
    assert_events(y, TIMES + [1.0, 9.0], LABELS + ["before", "after"])  # exact float64, "" stays ""
    assert y.bad_intervals == [[3.0, 3.5]]
    # what other NWB tools see: a core EventsTable "events" on the session clock
    from pynwb import NWBHDF5IO
    with NWBHDF5IO(p, "r") as io:
        nwb = io.read()
        ev = nwb.events["events"]
        assert type(ev).__name__ == "EventsTable"
        stamps = ev["timestamp"].data[:]
        assert np.all(np.diff(stamps) >= 0)  # ascending
        assert pairs(stamps, [str(s) for s in ev["label"].data[:]]) == pairs(x.events.times, x.events.labels)
        assert nwb.acquisition["ElectricalSeries"].starting_time == T0  # same clock
        assert nwb.trials is None


def test_nwb_processed_signal_and_no_events():
    x = make(history=[{"op": "Bandpass"}])  # processed: signal in processing/, events still in acquisition
    y, _, _ = roundtrip(x, "nwb")
    assert_events(y)
    y, _, p = roundtrip(make(times=[], labels=[]), "nwb")
    assert y.n_events == 0 and y.events.labels == []
    import h5py
    with h5py.File(p, "r") as f:
        assert "events" not in f["acquisition"] and ("events" not in f or not len(f["events"]))


# --- FIF ---------------------------------------------------------------------------------------------
def test_fif_events_exact_and_as_mne_sees_them():
    import mne
    x = make(times=TIMES + [9.0, 7.3], labels=LABELS + ["after", "BAD cue"], t0=2.5004)  # t0 off the grid
    y, warnings, p = roundtrip(x, "fif")
    assert any("outside the recording" in m for m in warnings) and any('"BAD cue"' in m for m in warnings)
    assert_events(y, TIMES + [9.0, 7.3], LABELS + ["after", "BAD cue"])  # exact from the NIMS JSON
    assert abs(y.t0 - 2.5004) < 1e-12
    np.testing.assert_allclose(y.bad_intervals, [[3.0, 3.5]], atol=1e-6)
    # MNE: ordinary annotations next to BAD_artifact, onsets on the raw clock
    raw = mne.io.read_raw_fif(p, verbose="error")
    ann = [(round(float(o), 5), str(d)) for o, d in zip(raw.annotations.onset, raw.annotations.description)]
    assert (3.0, "BAD_artifact") in ann and (3.12346, "stim ch5") in ann and (7.3, "event BAD cue") in ann
    assert not any(d == "after" for _, d in ann)  # outside the recording: MNE keeps no annotation there
    ev, ids = mne.events_from_annotations(raw, verbose="error")
    assert "DIN1" in ids and "BAD_artifact" not in ids


def test_fif_events_from_annotations_only():
    """Without the NIMS JSON (or after editing the annotations in MNE) the annotations are the events."""
    import mne
    x = make()
    _, _, p = roundtrip(x, "fif")
    raw = mne.io.read_raw_fif(p, preload=True, verbose="error")
    raw.info["description"] = None
    p2 = os.path.join(os.path.dirname(p), "plain_raw.fif")
    raw.save(p2, verbose="error")
    y = find_reader(p2).func(p2)
    assert_events(y, atol=1e-5)  # float32 onsets; "자극" decoded from MNE's "&#51088;&#44537;"
    raw = mne.io.read_raw_fif(p, preload=True, verbose="error")
    raw.annotations.append(6.0, 0.0, "added in MNE")
    p3 = os.path.join(os.path.dirname(p), "edited_raw.fif")
    raw.save(p3, verbose="error")
    y = find_reader(p3).func(p3)
    assert y.n_events == len(TIMES) + 1 and "added in MNE" in y.events.labels
    assert y.channels == [1, 2] and y.t0 == T0  # the rest of the NIMS metadata still applies


# --- EDF+ --------------------------------------------------------------------------------------------
def test_edf_events_tal_annotations():
    import mne
    labels = [s if s else "event" for s in LABELS]  # EDF+ has no empty annotation text
    x = make(times=TIMES + [1.0, 7.7], labels=LABELS + ["before", "after\nnext"])
    y, warnings, p = roundtrip(x, "edf")
    assert any("outside the recording" in m for m in warnings) and any('saved as "event"' in m for m in warnings)
    assert y.t0 == 0.0  # EDF has no t0: events keep their position relative to the file start
    assert_events(y, TIMES, labels, shift=-T0, atol=1e-6)  # µs resolution; Korean through UTF-8
    assert y.bad_intervals == [[0.5, 1.0]]
    raw = mne.io.read_raw_edf(p, verbose="error")
    assert "자극" in list(raw.annotations.description) and "BAD_artifact" in list(raw.annotations.description)
    # an event label with a line break: replaced by a space, the rest is kept
    y, warnings, _ = roundtrip(make(times=[3.0], labels=["after\nnext"]), "edf")
    assert y.events.labels == ["after next"] and any("control characters" in m for m in warnings)


def test_edf_many_events_spread_over_records():
    rng = np.random.default_rng(3)
    n = 3000
    times = np.sort(T0 + rng.uniform(0, 4.9, n))
    times[10] = times[11]  # a duplicate time
    labels = [f"stim ch{i % 7}" if i % 3 else "DIN1" for i in range(n)]
    labels[5] = "BAD start"  # would be a bad segment: saved as "event BAD start"
    y, warnings, p = roundtrip(make(times=times, labels=labels), "edf")
    want = ["event BAD start" if s == "BAD start" else s for s in labels]
    assert_events(y, times, want, shift=-T0, atol=1e-6)
    assert y.bad_intervals == [[0.5, 1.0]]
    from nims.modlib.internal.io.edf_header import read_edf_header
    h = read_edf_header(p)
    assert h["n_records"] == 5 and h["n_annotations"] == n
    # the TALs are spread evenly: the annotation channel is about total size / records, not total size
    with open(p, "rb") as fh:
        hdr = fh.read(256 * 4)
    ns = int(hdr[252:256])
    spr = [int(hdr[256 + ns * 216 + 8 * i: 256 + ns * 216 + 8 * (i + 1)]) for i in range(ns)]
    total = sum(len(f"+{t - T0:.6f}") + len(s.encode()) + 3 for t, s in zip(times, want))
    assert spr[-1] * 2 < total / 5 * 1.3, (spr, total)


# --- MATLAB / Binary .dat / CSV / NIMS .npz ------------------------------------------------------------
def test_mat_events_v5_and_v73():
    from scipy.io import loadmat
    x = make(times=TIMES + [9.0], labels=LABELS + ["after"])
    for version in ("5", "7.3"):
        y, warnings, p = roundtrip(x, "mat", version=version)
        assert not warnings
        np.testing.assert_array_equal(y.events.times, x.events.times)  # exact, original order
        assert y.events.labels == x.events.labels and y.t0 == T0
    m = loadmat(roundtrip(x, "mat")[2])  # plain MATLAB variables
    np.testing.assert_array_equal(m["event_times"].ravel(), x.events.times)
    assert [str(v[0]) if v.size else "" for v in m["event_labels"].ravel()] == x.events.labels
    y, _, _ = roundtrip(make(times=[], labels=[]), "mat")
    assert y.n_events == 0 and y.events.labels == []


def test_dat_events_in_sidecar():
    y, _, p = roundtrip(make(), "dat")
    assert_events(y)
    with open(os.path.splitext(p)[0] + ".json", encoding="utf-8") as fh:
        side = json.load(fh)
    assert pairs(side["event_times"], side["event_labels"]) == pairs(TIMES, LABELS)
    y, _, p = roundtrip(make(times=[], labels=[]), "dat")
    with open(os.path.splitext(p)[0] + ".json", encoding="utf-8") as fh:
        assert "event_times" not in json.load(fh)
    assert y.n_events == 0


def test_csv_events_sidecar():
    x = make(times=TIMES + [3.3], labels=LABELS + ["two\nlines"], n=2000)
    y, _, p = roundtrip(x, "csv")
    ev = os.path.splitext(p)[0] + ".events.csv"
    assert os.path.isfile(ev)
    assert_events(y, TIMES + [3.3], LABELS + ["two\nlines"])
    assert abs(y.t0 - T0) < 1e-9  # same clock as the time column
    # saving again without events removes the stale sidecar
    with collect():
        write(make(times=[], labels=[], n=2000), p)
    assert not os.path.exists(ev)
    y = find_reader(p).func(p)
    assert y.n_events == 0


def test_npz_events_lossless():
    x = make()
    y, _, _ = roundtrip(x, "npz")
    np.testing.assert_array_equal(y.events.times, x.events.times)
    assert y.events.labels == x.events.labels


def test_nan_event_times_are_dropped_with_a_warning():
    x = make(times=[3.0, float("nan"), 4.0], labels=["a", "b", "c"])
    for ext in ("nwb", "fif", "edf", "dat", "csv"):
        y, warnings, _ = roundtrip(x, ext)
        assert any("NaN/inf" in m for m in warnings), (ext, warnings)
        assert sorted(y.events.labels) == ["a", "c"], ext


# --- the Events block after a round trip -----------------------------------------------------------------
def test_events_block_from_recording_after_roundtrip():
    x = make()
    for ext in ("nwb", "fif", "edf", "mat", "dat", "csv", "npz", "rhs"):
        with collect():
            y, _, _ = roundtrip(x, ext)
        shift = -T0 if ext == "edf" else 0.0
        e = run_events(y, only="DIN1")
        tol = 1 / FS if ext == "rhs" else 1e-6
        assert np.allclose(sorted(e.times), [2.6 + shift, 5.5 + shift], atol=tol), (ext, e.times)
        assert set(e.labels) == {"DIN1"}, ext
        if ext != "rhs":  # Intan keeps DIN/stim labels as digital/stim channels (tested in test_intan_rhs)
            e = run_events(y, only="자극, stim ch5")
            assert sorted(e.labels) == ["stim ch5", "자극"], (ext, e.labels)
            e = run_events(y)  # the empty label gets the block's default label
            assert e.labels.count("event") == 1, ext


# --- all five facts (time, duration, kind, label, channel) ---------------------------------------------------
FULL = EventData([2.6, 3.1, 4.0, 5.5], labels=["stim", "trial", "a", "stim"], durations=[0.0, 0.75, 0.0, 0.0],
                 kinds=["", "TextMark", "Keyboard", ""], channels=[2, None, None, 1])


def full_signal():
    x = make()
    return x.derive(x.data, events=FULL)


def assert_full(y, facts=("durations", "kinds", "channels"), name="", shift=0.0):
    ev = y.events
    np.testing.assert_allclose(ev.times, FULL.times + shift, atol=1e-6, rtol=0, err_msg=name)
    assert ev.labels == FULL.labels, (name, ev.labels)
    if "durations" in facts:
        np.testing.assert_allclose(ev.durations, FULL.durations, atol=1e-6, rtol=0, err_msg=name)
    if "kinds" in facts:
        assert ev.kinds == FULL.kinds, (name, ev.kinds)
    if "channels" in facts:
        assert ev.event_channels == FULL.event_channels, (name, ev.event_channels)


def test_every_format_but_edf_keeps_all_five_facts():
    for ext in ("npz", "mat", "nwb", "fif", "dat", "csv", "rhs"):
        y, warnings, _ = roundtrip(full_signal(), ext)
        assert not [m for m in warnings if "event" in m.lower()], (ext, warnings)
        assert_full(y, name=ext)


def test_fif_annotations_hold_duration_and_channel():
    import mne
    _, _, p = roundtrip(full_signal(), "fif")
    raw = mne.io.read_raw_fif(p, verbose="error")
    ann = [(round(float(o), 6), float(d), str(s), tuple(c)) for o, d, s, c in
           zip(raw.annotations.onset, raw.annotations.duration, raw.annotations.description, raw.annotations.ch_names)
           if not str(s).startswith("BAD")]
    assert ann == [(2.6, 0.0, "stim", ("b",)), (3.1, 0.75, "trial", ()), (4.0, 0.0, "a", ()), (5.5, 0.0, "stim", ("a",))]


def test_fif_annotations_from_other_tools_give_durations_and_channels():
    import mne
    _, _, p = roundtrip(make(times=[], labels=[]), "fif")
    raw = mne.io.read_raw_fif(p, preload=True, verbose="error")
    raw.info["description"] = ""  # as if written by another tool: no NIMS metadata
    # no meas_date: MNE counts the onsets from the first sample (t0 = 2.5 s)
    raw.set_annotations(mne.Annotations([0.5, 1.0], [0.25, 0.0], ["sleep", "tone"], ch_names=[("b",), ()]))
    q = os.path.join(TMP.name, "other_raw.fif")
    raw.save(q, overwrite=True, verbose="error")
    y = find_reader(q).func(q)
    np.testing.assert_allclose(y.events.times, [3.0, 3.5], atol=1e-5)
    assert y.events.labels == ["sleep", "tone"] and list(y.events.durations) == [0.25, 0.0]
    assert y.events.event_channels == [2, None]  # MNE channel "b" is channel 2 here


def test_edf_keeps_durations_and_says_what_it_cannot_keep():
    y, warnings, _ = roundtrip(full_signal(), "edf")
    assert_full(y, facts=("durations",), name="edf", shift=-T0)  # EDF has no t0
    assert any("kinds and channels were not stored" in m for m in warnings), warnings
