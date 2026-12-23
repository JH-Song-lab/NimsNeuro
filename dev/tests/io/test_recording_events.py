"""Events stored in recordings (Intan digital in / stim, MNE annotations, NWB trials) reach the Events block."""
import os
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import numpy as np
from PySide6.QtWidgets import QApplication

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS, find_reader
from nims.framework.core.warnings import collect
from nims.framework.datatype import EventData, SignalData

APP = QApplication.instance() or QApplication([])
load_plugins()
from nims.framework.gui.views import load_views  # noqa: E402

load_views()
FS = 1000.0


def run(name, inputs, **params):
    spec = PROCESSORS[name]
    return spec.run(spec.params_cls(**params), inputs)


def expect_error(fn, *fragments):
    try:
        fn()
    except ValueError as e:
        for f in fragments:
            assert f in str(e), (f, str(e))
        return
    raise AssertionError("ValueError expected")


# --- events stored in the recording ---------------------------------------------------------------
def test_events_from_recording():
    x = SignalData(data=np.zeros((1, 5000)), fs=FS, channels=[1], t0=1.0,
                   events=EventData([1.5, 2.0, 3.0, 4.5], labels=["DIN1", "stim ch5", "DIN1", ""]))
    e = run("Events", {"in": x}, source="From recording")["out"]
    assert list(e.times) == [1.5, 2.0, 3.0, 4.5] and e.labels == ["DIN1", "stim ch5", "DIN1", "event"]
    e = run("Events", {"in": x}, source="From recording", only="stim ch5, DIN1")["out"]
    assert list(e.times) == [1.5, 2.0, 3.0]  # absolute times, "relative" does not apply
    expect_error(lambda: run("Events", {"in": x}, source="From recording", only="DIN9"),
                 'no stored events with labels "DIN9"', "DIN1, event, stim ch5")
    expect_error(lambda: run("Events", {"in": None}, source="From recording"), "connect the recording")
    empty = SignalData(data=np.zeros((1, 100)), fs=FS, channels=[1])
    expect_error(lambda: run("Events", {"in": empty}, source="From recording"), "no stored events")
    # the events travel through signal blocks (derive) and npz files
    y = x.derive(x.data * 2)
    assert list(y.events.times) == list(x.events.times) and y.events.labels == x.events.labels


def test_intan_din_and_stim_events_from_recording():
    from nims.framework.io.writer_registry import write
    fs = 20000.0
    x = SignalData(data=np.zeros((2, 4000), np.float32), fs=fs, channels=[1, 5], t0=1.0,
                   events=EventData([1.01, 1.05, 1.07, 1.1], labels=["DIN1", "stim ch5", "DIN1", "stim ch5"]))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        with collect():
            p = write(x, os.path.join(tmp, "rec.rhs"))
        y = find_reader(p).func(p)
    e = run("Events", {"in": y}, source="From recording", only="DIN1")["out"]
    assert np.allclose(e.times, [1.01, 1.07], atol=1 / fs) and set(e.labels) == {"DIN1"}
    e = run("Events", {"in": y}, source="From recording", only="stim ch5")["out"]
    assert np.allclose(e.times, [1.05, 1.1], atol=1 / fs)
    expect_error(lambda: run("Events", {"in": y}, source="From recording", only="DIN7"), "DIN1", "stim ch5")


def test_mne_annotations_become_events():
    import mne
    info = mne.create_info(["a", "b"], FS, "eeg")
    raw = mne.io.RawArray(np.zeros((2, 5000)), info, first_samp=2000, verbose="error")
    raw.set_annotations(mne.Annotations([0.5, 1.0, 2.0, 3.0], [0, 0.2, 0, 0], ["stim", "BAD_x", "tone", "stim"]))
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "ann_raw.fif")
        raw.save(p, overwrite=True, verbose="error")
        spec = find_reader(p)
        x = spec.func(p)
        assert x.t0 == 2.0  # first_samp / fs; annotation times are on the same clock
        assert np.allclose(x.events.times, [2.5, 4.0, 5.0]) and x.events.labels == ["stim", "tone", "stim"]
        assert np.allclose(x.bad_intervals, [[3.0, 3.2]])
        assert spec.probe(p)["summary"]["events"] == 3 and x.summary()["events"] == 3
        e = run("Events", {"in": x}, source="From recording", only="stim")["out"]
        E = run("Epochs", {"in": x, "events": e}, before=0.1, after=0.2)["out"]
        assert E.n_epochs == 2 and E.epoch_labels == ["stim", "stim"]


def test_nwb_trials_and_annotations_become_events():
    from pynwb import NWBHDF5IO
    from pynwb.misc import AnnotationSeries

    from nims.framework.io.writer_registry import write
    x = SignalData(data=np.zeros((2, 4000), np.float32), fs=FS, channels=[1, 2], t0=0.0)
    with tempfile.TemporaryDirectory() as tmp:
        p = write(x, os.path.join(tmp, "rec.nwb"))
        with NWBHDF5IO(p, "a") as io:
            nwb = io.read()
            nwb.add_trial_column("condition", "stimulus condition")
            for a, cond in [(0.5, "left"), (1.5, "right"), (2.5, "left")]:
                nwb.add_trial(start_time=a, stop_time=a + 0.5, condition=cond)
            nwb.add_acquisition(AnnotationSeries(name="marks", data=["lick", "reward"], timestamps=[1.0, 3.0]))
            io.write(nwb)
        y = find_reader(p).func(p)
        assert np.allclose(y.events.times, [0.5, 1.0, 1.5, 2.5, 3.0])
        assert y.events.labels == ["left", "lick", "right", "left", "reward"]
        assert find_reader(p).probe(p)["summary"]["events"] == 5
        e = run("Events", {"in": y}, source="From recording", only="left")["out"]
        assert list(e.times) == [0.5, 2.5]
