"""Readers E: what a file says about the whole recording (SignalData.recording: start, subject, the recorder's
filters, device, session) is read from MNE / NWB / Intan / TDT headers, follows the data through blocks, is shown
in Details and comes back from every NIMS-written format; the NWB writer puts it where NWB tools look. Patient
names are never read."""
import datetime as dt
import os
import tempfile

import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS, find_reader
from nims.framework.datatype import SignalData
from nims.framework.io.writer_registry import write
from nims.modlib.internal.io.recording_info import from_intan, from_mne, from_tdt, iso

load_plugins()
TMP = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
REC = {"start": "2024-05-02T09:30:00+00:00",
       "subject": {"id": "M12", "species": "Mus musculus", "sex": "female", "age": "P90D"},
       "filters": {"highpass_hz": 0.1, "lowpass_hz": 7500.0, "notch_hz": 60.0},
       "device": {"name": "Intan RHS", "manufacturer": "Intan Technologies"},
       "session": {"id": "S3", "experimenter": "J. Song", "lab": "NIMS lab"}}


def signal(**kw):
    rng = np.random.default_rng(0)
    return SignalData(data=(rng.normal(size=(2, 3000)) * 50).astype(np.float32), fs=1000.0, t0=1.0, channels=[1, 2],
                      channel_names=["a", "b"], recording=dict(REC), **kw)


def test_mne_info_gives_start_subject_without_names_and_set_filters():
    import mne
    info = mne.create_info(["a"], 1000.0, ["eeg"])
    info.set_meas_date(dt.datetime(2024, 5, 2, 9, 30, tzinfo=dt.timezone.utc))
    with info._unlock():
        info["subject_info"] = {"his_id": "P7", "sex": 2, "first_name": "Jane", "last_name": "Doe",
                                "birthday": dt.date(1985, 3, 17)}
        info["highpass"], info["lowpass"] = 0.5, 500.0  # 500 Hz = Nyquist: no lowpass was set
    rec = from_mne(info)
    assert rec == {"start": "2024-05-02T09:30:00+00:00", "filters": {"highpass_hz": 0.5},
                   "subject": {"id": "P7", "sex": "female", "birthday": "1985-03-17"}}


def test_intan_header_filters_and_tdt_info():
    h = {"actual_lower_bandwidth": 0.0945, "actual_upper_bandwidth": 7603.8, "dsp_enabled": 1,
         "actual_dsp_cutoff_frequency": 1.17, "notch_filter_mode": 2}
    assert from_intan(h, "Intan RHD") == {
        "filters": {"highpass_hz": 0.0945, "lowpass_hz": 7603.8, "dsp_cutoff_hz": 1.17, "notch_hz": 60.0},
        "device": {"name": "Intan RHD", "manufacturer": "Intan Technologies"}}
    assert "dsp_cutoff_hz" not in from_intan(dict(h, dsp_enabled=0), "x")["filters"]
    assert from_tdt({"start_date": dt.datetime(2022, 2, 8, 6, 53), "subject": "R4", "user": "jh"}) == {
        "start": "2022-02-08T06:53:00", "subject": {"id": "R4"}, "session": {"experimenter": "jh"}}
    assert iso(dt.datetime(1970, 1, 12)) is None  # an unset clock


def test_recording_follows_the_data_and_shows_in_details():
    x = signal()
    spec = PROCESSORS["Time editor"]
    y = spec.run(spec.params_cls(ranges="0-1"), {"in": x})["out1"]
    assert y.recording == REC and x.details()["recording"] == REC
    assert x.inherit()["recording"] == REC  # e.g. spectra and spikes computed from it


def test_every_nims_written_format_gives_it_back():
    for ext in ("npz", "mat", "dat", "fif", "rhs", "nwb"):
        path = write(signal(), os.path.join(TMP.name, f"rec.{ext}"))
        y = find_reader(path).func(path)
        y = y["out"] if isinstance(y, dict) else y
        for key, value in REC.items():
            assert y.recording.get(key) == value, (ext, key, y.recording.get(key))


def test_nwb_tools_see_start_subject_session_and_filters():
    from pynwb import NWBHDF5IO
    path = write(signal(), os.path.join(TMP.name, "seen.nwb"))
    with NWBHDF5IO(path, "r") as io:
        nwb = io.read()
        assert nwb.session_start_time == dt.datetime(2024, 5, 2, 9, 30, tzinfo=dt.timezone.utc)
        assert nwb.subject.subject_id == "M12" and nwb.subject.sex == "F" and nwb.subject.age == "P90D"
        assert nwb.session_id == "S3" and list(nwb.experimenter) == ["J. Song"] and nwb.lab == "NIMS lab"
        assert "Intan RHS" in nwb.devices
        es = nwb.acquisition["ElectricalSeries"]
        assert es.filtering.startswith("recorder: highpass 0.1 Hz, lowpass 7500 Hz, notch 60 Hz")


TESTDATA = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "testdata")


def test_public_example_files():
    """Real files (testdata/, downloaded; not in git): without that folder it checks nothing."""
    if not os.path.isdir(TESTDATA):
        return
    cases = {
        "edf/metadata_annotations/full_metadata.edf":
            {"start": "2024-05-02T09:30:00+00:00", "subject": {"sex": "female", "birthday": "1985-03-17",
                                                              "id": "SYNTH-001"},
             "filters": {"highpass_hz": 10.0, "lowpass_hz": 35.0}},
        "nwb/ecephys_tutorial_v2.5.0.nwb": {"start": "2022-10-12T12:16:56.588593+02:00"},
        "intan/intan_rhd_test_1.rhd": {"filters": {"highpass_hz": 0.094529, "lowpass_hz": 7603.765137,
                                                   "dsp_cutoff_hz": 1.165828, "notch_hz": 50.0}},
    }
    for rel, want in cases.items():
        path = os.path.join(TESTDATA, *rel.split("/"))
        if not os.path.exists(path):
            continue
        y = find_reader(path).func(path)
        y = y["out"] if isinstance(y, dict) else y
        for k, v in want.items():
            assert y.recording.get(k) == v, (rel, k, y.recording.get(k))
        assert "Synthetic" not in str(y.recording) and "first_name" not in str(y.recording)  # no patient names
