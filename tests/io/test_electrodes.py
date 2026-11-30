"""Electrode facts readers take from the files (SignalData.electrodes): probe positions, impedance, location, group,
channel type / unit, scalp positions — kept through blocks that renumber channels, saved by NIMS / NWB / .dat, and
offered as the "From the recording" channel map.

The last test also reads the public example files in testdata/ (NeuralEnsemble/ephy_testing_data, not in git:
see docs/DEVELOPING.md, 테스트); without that folder it checks nothing."""
import os
import tempfile

import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core.params import from_dict
from nims.framework.core.registry import PROCESSORS, READERS
from nims.framework.datatype import SignalData
from nims.framework.datatype.lazy import close_files
from nims.framework.datatype.channel_map import BY_CHANNEL, HEAD, RECORDING, from_recording
from nims.framework.io.writer_registry import write

load_plugins()
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TESTDATA = os.path.join(ROOT, "testdata")


def signal(n_ch=4, n=3000):
    rng = np.random.default_rng(0)
    ids = list(range(1, n_ch + 1))
    el = {str(c): {"x": float(16 * (c % 2)), "y": float(20 * (c // 2)), "frame": "probe", "location": "CA1",
                   "group": "shank0", "impedance": 1e5 * c} for c in ids}
    return SignalData(data=rng.normal(size=(n_ch, n)).astype(np.float32), fs=1000.0, channels=ids, electrodes=el)


def run(name, x, **params):
    spec = PROCESSORS[name]
    return spec.run(from_dict(spec.params_cls, params), {"in": x})


def test_nwb_dat_and_nims_files_keep_the_electrodes():
    x = signal()
    with tempfile.TemporaryDirectory() as tmp:
        for fmt, reader in (("NWB", "NWB"), ("Binary .dat", "Binary .dat"), ("NIMS .npz", "NIMS data")):
            path = write(x, os.path.join(tmp, f"rec_{fmt[:3]}"), format=fmt, **({"dtype": "float32"}
                                                                                  if fmt == "Binary .dat" else {}))
            y = READERS[reader].func(path)
            for c in x.channels:
                got, want = y.electrode(c), x.electrode(c)
                for k in ("x", "y", "frame", "location", "impedance"):
                    assert got.get(k) == want[k], (fmt, c, k, got)
        close_files()


def test_kilosort_positions_beside_a_dat_are_placed_by_the_channel_map():
    x = signal(n_ch=4)
    with tempfile.TemporaryDirectory() as tmp:
        dat = os.path.join(tmp, "temp.dat")
        np.ascontiguousarray(x.data.T).astype(np.int16).tofile(dat)
        with open(os.path.join(tmp, "params.py"), "w") as fh:
            fh.write("dat_path = 'temp.dat'\nn_channels_dat = 4\ndtype = 'int16'\nsample_rate = 1000.\n")
        np.save(os.path.join(tmp, "channel_map.npy"), np.array([3, 0, 1]))          # .dat channel 2 (id 3): none
        np.save(os.path.join(tmp, "channel_positions.npy"), np.array([[0., 60.], [0., 0.], [16., 20.]]))
        y = READERS["Binary .dat"].func(dat)
        assert y.electrode(4) == {"x": 0.0, "y": 60.0, "frame": "probe"}
        assert y.electrode(1) == {"x": 0.0, "y": 0.0, "frame": "probe"}
        assert y.electrode(2) == {"x": 16.0, "y": 20.0, "frame": "probe"} and y.electrode(3) == {}
        close_files()


def test_mne_files_give_channel_types_units_and_scalp_positions():
    import mne
    info = mne.create_info(["Fp1", "Cz", "EOG1", "STI"], 250.0, ["eeg", "eeg", "eog", "stim"])
    raw = mne.io.RawArray(np.zeros((4, 500)), info, verbose=False)
    raw.set_montage("standard_1020", on_missing="ignore", verbose=False)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "eeg_raw.fif")
        raw.save(path, verbose=False)
        y = READERS["MNE FIF"].func(path) if "MNE FIF" in READERS else next(
            s for s in READERS.values() if s.matches(".fif")).func(path)
    cz = y.electrode(2)
    assert cz["type"] == "eeg" and cz["unit"] == "uV" and cz["frame"] == "head"
    assert abs(cz["z"] - raw.info["chs"][1]["loc"][2] * 1000) < 1e-3         # mm (FIF keeps float32)
    assert y.electrode(3)["type"] == "eog" and "x" not in y.electrode(3)     # no position: none invented
    assert y.electrode(4)["type"] == "stim"


def test_electrodes_follow_channels_that_get_new_ids():
    x = signal(n_ch=6)
    out = run("Channel editor", x, groups="5, 2, ch1-ch3", renumber=True)["out1"]
    assert out.channels == [1, 2, 3]
    assert out.electrode(1) == x.electrode(5) and out.electrode(2) == x.electrode(2) and out.electrode(3) == {}
    spec = PROCESSORS["Stitch (channels)"]
    y = signal(n_ch=2)
    st = spec.run(spec.params_cls(), {"in": [x, y]})["out"]
    assert st.channels == list(range(1, 9)) and st.electrode(7) == y.electrode(1) and st.electrode(6) == x.electrode(6)
    sources = run("FastICA artifact removal", x)["sources"]
    assert sources.electrodes == {}                                          # components are no electrodes


def test_the_recording_layout_comes_from_the_probe_positions():
    x = signal(n_ch=6)
    lay = from_recording(x.channels, x.electrodes)
    assert lay.origin == RECORDING and sorted(c.channel for c in lay.contacts) == x.channels
    assert (lay.rows, lay.cols) == (4, 2) and (lay.pitch_x, lay.pitch_y) == (16.0, 20.0)   # y 0 … 60 µm
    top = lay.contact_of(6)                                                   # y = 60 µm: the top row
    assert top.row == 0 and (top.x, top.y) == (0.0, 60.0) and lay.contact_of(1).row == 3
    head = {k: dict(v, frame="head", z=5.0) for k, v in x.electrodes.items()}
    assert from_recording(x.channels, head) is None and from_recording(x.channels, {}) is None
    names = [f"E{c}" for c in x.channels]
    h = from_recording(x.channels, head, kind=HEAD, names=names)       # the head positions: a head map in mm
    assert (h.kind, h.match, h.origin) == (HEAD, BY_CHANNEL, RECORDING) and from_recording(x.channels, x.electrodes, kind=HEAD) is None
    assert (h.contact_of(6).x, h.contact_of(6).y, h.contact_of(6).z, h.contact_of(6).name) == (0.0, 60.0, 5.0, "E6")


def test_public_example_files():
    """Real files (testdata/, downloaded; see the module docstring)."""
    if not os.path.isdir(TESTDATA):
        return
    from nims.framework.graph.model import DataNode
    rhd = DataNode(path=os.path.join(TESTDATA, "intan", "intan_rhd_test_1.rhd")).load()
    assert abs(rhd.electrode(1)["impedance"] - 1522639.375) < 1 and rhd.electrode(1)["unit"] == "uV"
    phy = DataNode(path=os.path.join(TESTDATA, "phy", "phy_example_0", "temp_wh.dat")).load()
    assert phy.electrode(1) == {"x": -18.0, "y": -117.1875, "frame": "probe"}
    assert from_recording(phy.channels, phy.electrodes) is not None
    nwb = DataNode(path=os.path.join(ROOT, "sample_dandidata_raw.nwb"))
    if os.path.exists(nwb.path):
        e = nwb.load().electrodes
        assert e["1"]["y"] == 20.0 and e["1"]["frame"] == "probe"
    eeg = DataNode(path=os.path.join(TESTDATA, "eeglab", "continuous", "one_file", "continuous_eeg.set")).load()
    assert eeg.electrode(1)["frame"] == "head" and eeg.electrode(1)["type"] == "eeg"
    close_files()
