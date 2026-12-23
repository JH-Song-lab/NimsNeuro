"""Files keep values, units and recordings (bug sweep, area 1): FIF channels without a unit, units through .dat and
Intan RHS, text channel ids through MATLAB, Spike2 offsets, Blackrock brpylib units, EDF NaN and long names,
packages and examples of For each frames, convert() on multi-output and folder recordings."""
import importlib.util
import os
import shutil
import struct
import tempfile
import zipfile

import numpy as np

from helpers.foreach import write_recs
from nims.framework.core import load_plugins
from nims.framework.core.registry import READERS
from nims.framework.core.warnings import collect
from nims.framework.datatype import SignalData, SpikeData
from nims.framework.datatype.lazy import close_files
from nims.framework.graph import examples
from nims.framework.graph import foreach as F
from nims.framework.graph import model as M
from nims.framework.graph.package import pack, unpack
from nims.framework.graph.serialize import Workspace
from nims.framework.io.writer_registry import WRITERS, load_writers

load_plugins()
load_writers()
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TESTDATA = os.path.join(ROOT, "testdata")


def _sig(units=("µV", "V", "g")):
    x = SignalData(data=np.array([[100.0, -50.0, 25.0, 3.0]] * len(units), np.float32), fs=1000.0,
                   channels=list(range(1, len(units) + 1)))
    x.unit = units[0]
    x.channel_units = {str(i + 1): u for i, u in enumerate(units) if u != units[0]}
    return x


def _read(path, reader):
    out = READERS[reader].func(path)
    return out["out"] if isinstance(out, dict) else out


def test_fif_channels_without_a_unit_keep_their_numbers():
    with tempfile.TemporaryDirectory() as tmp:
        x = _sig(("a.u.", "a.u.", "a.u."))
        p = WRITERS["MNE FIF"].write(x, os.path.join(tmp, "m.fif"), ch_type="misc")
        y = _read(p, "MNE formats" if "MNE formats" in READERS else next(n for n in READERS if "FIF" in n or "MNE" in n))
        assert np.allclose(np.asarray(y.data), np.asarray(x.data), rtol=1e-6)
        close_files()


def test_dat_and_intan_rhs_keep_the_channel_units():
    with tempfile.TemporaryDirectory() as tmp:
        x = _sig()
        for fmt, reader, ext, opts in (("Binary .dat", "Binary .dat", "dat", {"dtype": "float32"}),
                                       ("Binary .dat", "Binary .dat", "dat", {"dtype": "int16"}),
                                       ("Intan RHS", "Intan RHS", "rhs", {})):
            p = WRITERS[fmt].write(x, os.path.join(tmp, f"r{len(opts)}{opts.get('dtype', '')}.{ext}"), **opts)
            assert _read(p, reader).units() == ["µV", "V", "g"], (fmt, opts)
        close_files()


def test_matlab_keeps_text_channel_ids_of_spikes():
    sp = SpikeData(fs=1000.0, channels=["C3", "Fp1", "EEG_10"], waveforms=np.zeros((3, 8), np.float32),
                   spike_channel=np.array(["C3", "Fp1", "EEG_10"]), peak_index=np.array([10, 20, 30]))
    with tempfile.TemporaryDirectory() as tmp:
        for version in ("5", "7.3"):
            p = WRITERS["MATLAB .mat"].write(sp, os.path.join(tmp, f"s{version}.mat"), version=version)
            back = _read(p, "MATLAB")
            assert list(back.spike_channel) == ["C3", "Fp1", "EEG_10"], version


def test_spike2_values_include_the_channel_offset():
    from neo.rawio import Spike2RawIO
    from neo.rawio.spike2rawio import channelHeaderDesciption1
    src = os.path.join(TESTDATA, "spike2", "File_spike2_1.smr")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        patched = os.path.join(tmp, "offset.smr")
        buf = bytearray(open(src, "rb").read())
        r0 = Spike2RawIO(filename=src, try_signal_grouping=False)
        r0.parse_header()
        dt = np.dtype(channelHeaderDesciption1)
        for ci in range(len(r0._channel_infos)):
            pos = 512 + 140 * ci
            if np.frombuffer(buf[pos:pos + dt.itemsize], dtype=dt)[0]["kind"] == 1:   # the first waveform channel
                buf[pos + dt.itemsize + 4:pos + dt.itemsize + 8] = struct.pack("<f", 2.5)   # offset +2.5 V
                break
        open(patched, "wb").write(buf)
        r1 = Spike2RawIO(filename=patched, try_signal_grouping=False)
        r1.parse_header()
        raw = r1.get_analogsignal_chunk(0, 0, 0, 5, stream_index=0)
        want = r1.rescale_signal_raw_to_float(raw, dtype="float64", stream_index=0).ravel() * 1e6
        got = np.asarray(_read(patched, "Spike2 SMR").data)[0, :5]
        assert np.allclose(got, want, rtol=1e-6)
        del r0, r1
        close_files()


def test_blackrock_brpylib_scales_millivolt_channels_to_microvolts():
    if importlib.util.find_spec("brpylib") is None:
        return
    from nims.modules.reader import blackrock_nsx
    path = os.path.join(TESTDATA, "blackrock", "version_2_2", "events", "digital_input_trellis",
                        "digital_input_trellis.ns5")
    a = np.asarray(_read(path, "Blackrock NSx").data, float)
    b = np.asarray(blackrock_nsx._read_brpylib(path).data, float)
    n = min(a.shape[1], b.shape[1])
    assert np.allclose(a[:, :n], b[:, :n], rtol=1e-4, atol=1e-2)
    close_files()


def test_edf_nan_samples_and_long_channel_names():
    with tempfile.TemporaryDirectory() as tmp:
        x = SignalData(data=np.array([[np.nan] * 400, np.r_[np.full(5, 3.0), np.nan, np.full(394, 3.0)]],
                                     np.float32), fs=100.0, channels=[1, 2])
        with collect() as w:
            p = WRITERS["EDF+"].write(x, os.path.join(tmp, "n.edf"))        # all-NaN channel: no crash
        assert any("not numbers" in m for m in w.messages)
        y = _read(p, next(n for n in READERS if "EDF" in n or "MNE" in n))
        assert np.all(np.isfinite(np.asarray(y.data)))
        long = _sig(("µV", "g"))
        long.channel_names = ["VeryLongSensorName_A", "VeryLongSensorName_B"]
        p = WRITERS["EDF+"].write(long, os.path.join(tmp, "l.edf"))
        back = _read(p, next(n for n in READERS if "EDF" in n or "MNE" in n))
        assert back.units() == ["µV", "g"] and len(set(back.channel_names)) == 2
        close_files()


def test_a_package_takes_the_files_of_a_for_each_folder_and_kilosort_positions():
    with tempfile.TemporaryDirectory() as tmp:
        recs = os.path.join(tmp, "recs")
        os.makedirs(recs)
        write_recs(recs, n=2)
        ks = os.path.join(tmp, "ks")
        os.makedirs(ks)
        x = SignalData(data=np.zeros((2, 100), np.float32), fs=1000.0, channels=[1, 2])
        dat = WRITERS["Binary .dat"].write(x, os.path.join(ks, "rec.dat"))
        np.save(os.path.join(ks, "channel_positions.npy"), np.array([[0.0, 0.0], [0.0, 25.0]]))
        np.save(os.path.join(ks, "channel_map.npy"), np.array([0, 1]))
        g = M.Graph()
        F.new_frame(g, pattern=os.path.join(recs, "*.npz"))
        g.add_node(M.DataNode(path=dat))
        pkg = os.path.join(tmp, "p.nimspkg")
        pack(Workspace(g, os.path.join(tmp, "ws.nimsws")), pkg, log=lambda m: None)
        names = zipfile.ZipFile(pkg).namelist()
        assert sum(n.endswith(".npz") for n in names) == 2 and any(n.endswith("channel_positions.npy") for n in names)
        shutil.rmtree(recs)
        shutil.rmtree(ks)
        back = Workspace.load(unpack(pkg, os.path.join(tmp, "out"))).graph
        frame = next(n for n in back.nodes.values() if isinstance(n, M.ForEachNode))
        assert len(frame.resolved_files()) == 2 and all(os.path.exists(f) for f in frame.resolved_files())
        data = next(n for n in back.nodes.values() if type(n) is M.DataNode)
        assert data.load().electrodes["2"]["y"] == 25.0
        data.unload()


def test_an_example_of_nested_folders_replaced_and_with_a_save_template():
    with tempfile.TemporaryDirectory() as tmp:
        root = os.path.join(tmp, "examples")
        nested = os.path.join(tmp, "nested")
        for sub in ("m1", "m2"):
            os.makedirs(os.path.join(nested, sub))
            write_recs(os.path.join(nested, sub), n=1)
        g = M.Graph()
        fr = F.new_frame(g, pattern=os.path.join(nested, "**", "*.npz"))
        sv = fr.inner.add_node(M.SinkNode("save", path=os.path.join(tmp, "mine", "{name}_out.npz")))
        fr.inner.connect(fr.current_node(), "out", sv, "in")
        info = examples.save_as_example(Workspace(g), "Ex", folder=root)
        shutil.rmtree(nested)
        back = Workspace.load(info["path"]).graph
        frame = next(n for n in back.nodes.values() if isinstance(n, M.ForEachNode))
        assert len(frame.resolved_files()) == 2 and all(os.path.exists(f) for f in frame.resolved_files())
        save = next(n for n in frame.inner.nodes.values() if isinstance(n, M.SinkNode))
        assert save.path.startswith("{folder}")
        # replacing the example leaves nothing of the old one
        g2 = M.Graph()
        one = os.path.join(tmp, "one")
        os.makedirs(one)
        write_recs(one, n=1)
        F.new_frame(g2, pattern=os.path.join(one, "*.npz"))
        info = examples.save_as_example(Workspace(g2), "Ex", folder=root)
        files = [f for _, _, fs in os.walk(os.path.join(root, "Ex")) for f in fs]
        assert sorted(files) == ["Ex.nimsws", "rec0.npz"] and examples.list_examples(root) == [("Ex", info["path"])]


def test_convert_takes_the_main_output_and_folder_recordings():
    from nims.framework.io.convert import convert
    with tempfile.TemporaryDirectory() as tmp:
        out = convert(os.path.join(TESTDATA, "intan", "intan_rhs_test_1.rhs"), os.path.join(tmp, "a.npz"))
        assert SignalData.load(out).n_channels > 0
        tdt = os.path.join(TESTDATA, "tdt", "dataset_1_single_block")
        if os.path.isdir(tdt):
            out = convert(tdt, os.path.join(tmp, "b.npz"))
            assert SignalData.load(out).n_samples > 0
        close_files()


def test_an_example_keeps_save_templates_that_still_run():
    """{name} subfolders survive the move next to the recordings; a frame without files keeps its template."""
    with tempfile.TemporaryDirectory() as tmp:
        recs = os.path.join(tmp, "recs")
        os.makedirs(recs)
        write_recs(recs, n=2)
        g = M.Graph()
        fr = F.new_frame(g, pattern=os.path.join(recs, "*.npz"))
        sv = fr.inner.add_node(M.SinkNode("save", path=os.path.join(tmp, "out", "{name}", "result.npz")))
        fr.inner.connect(fr.current_node(), "out", sv, "in")
        none = F.new_frame(g, pos=(0, 500), pattern="")
        none.set_source(mode=M.ForEachNode.NONE)
        gen = none.inner.add_node(M.ProcessorNode("Signal generator", {"n_channels": 1, "duration": 0.1}))
        sv2 = none.inner.add_node(M.SinkNode("save", path=os.path.join(tmp, "out", "run_{value}.npz")))
        none.inner.connect(gen, "out", sv2, "in")
        none.set_sweep(gen.id, "seed", [1, 2])
        info = examples.save_as_example(Workspace(g), "T", folder=os.path.join(tmp, "ex"))
        from nims.framework.graph.foreach_run import check_frame
        for frame in (n for n in Workspace.load(info["path"]).graph.nodes.values() if isinstance(n, M.ForEachNode)):
            assert not check_frame(frame)
            save = next(n for n in frame.inner.nodes.values() if isinstance(n, M.SinkNode))
            assert save.path == os.path.join("{folder}", "{name}", "result.npz") or save.path.endswith("run_{value}.npz")


def test_edf_one_inf_sample_does_not_squeeze_the_channel():
    with tempfile.TemporaryDirectory() as tmp:
        d = np.full((1, 1000), 500.0, np.float32)
        d[0, 500] = np.inf
        with collect():
            p = WRITERS["EDF+"].write(SignalData(data=d, fs=100.0, channels=[1]), os.path.join(tmp, "i.edf"))
        y = np.asarray(_read(p, next(n for n in READERS if "EDF" in n or "MNE" in n)).data)[0]
        assert abs(np.median(y) - 500.0) < 0.1
        close_files()
