"""File format conversion: writer registry, writer -> reader round trips, metadata-only probes,
Save block formats and the convert() utility."""
import contextlib
import importlib.util
import io
import json
import os
import tempfile

import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core.registry import READERS, find_reader
from nims.framework.datatype import ClusterData, DataObject, EventData, SignalData, SpikeData, TableData
from nims.framework.graph.engine import Engine
from nims.framework.graph.model import DONE, STALE, DataNode, Graph, SinkNode
from nims.framework.graph.serialize import Workspace
from nims.framework.io.writer_registry import WRITERS, find_writer, write

load_plugins()


def signal(n_ch=4, n=12_000, fs=1000.0, seed=0) -> SignalData:
    rng = np.random.default_rng(seed)
    return SignalData(data=(rng.normal(size=(n_ch, n)) * 50).astype(np.float32), fs=fs, t0=2.5,
                      channels=[1, 2, 5, 7][:n_ch], channel_names=["a", "b", "", "d"][:n_ch],
                      bad_intervals=[[3.0, 3.5], [7.0, 8.25]], bad_channels=[5],
                      history=[{"op": "Bandpass", "low": 300}], header={"rec": "x"},
                      source={"format": "rhs", "name": "x.rhs", "path": "x.rhs"})


def clusters(n=300, seed=1) -> ClusterData:
    rng = np.random.default_rng(seed)
    return ClusterData(fs=30000.0, channels=[1, 2], waveforms=rng.normal(size=(n, 40)).astype(np.float32),
                       spike_channel=np.repeat([1, 2], n // 2), peak_index=np.sort(rng.integers(0, 100_000, n)),
                       pre=10, post=30, t0=0.5, labels=rng.integers(-1, 2, n), features=rng.normal(size=(n, 2)),
                       metrics=[{"channel": 1, "label": 0, "n": 5, "p2p": 3.0, "iso": None}],
                       clustering={"algorithm": "KMeans"}, bad_intervals=[[1.0, 2.0]])


def read(path):
    spec = find_reader(path)
    assert spec is not None, path
    return spec, spec.func(path)


def assert_same_signal(x, y, atol=0.0, marks=True, ids=True, t0=True):
    assert y.data.shape == x.data.shape and y.data.dtype == np.float32
    np.testing.assert_allclose(y.data, x.data, atol=atol, rtol=0)
    assert y.fs == x.fs
    if t0:
        assert abs(y.t0 - x.t0) < 1e-9
    if ids:
        assert list(y.channels) == list(x.channels)
    if marks:
        assert [list(map(float, iv)) for iv in y.bad_intervals] == x.bad_intervals
        assert list(y.bad_channels) == x.bad_channels


def assert_probe_matches(path, obj):
    spec = find_reader(path)
    info = spec.probe(path)
    assert info["kind"] == obj.kind
    assert info["summary"] == obj.summary(), (info["summary"], obj.summary())
    assert isinstance(info.get("header"), dict)


# --- registry ---------------------------------------------------------------------
def test_writer_registry():
    for name in ("NIMS .npz", "NWB", "MATLAB .mat", "Binary .dat", "CSV", "EDF+", "MNE FIF"):
        assert name in WRITERS, name
    assert find_writer("NWB").extension == "nwb"
    assert find_writer("out/x.NWB").name == "NWB"
    assert find_writer("x.unknown") is None
    nwb = WRITERS["NWB"]
    assert nwb.with_extension("a/b.npz") == "a/b.nwb"
    assert nwb.with_extension("a/b") == "a/b.nwb"
    assert nwb.with_extension("a/b.v2") == "a/b.v2.nwb"
    assert nwb.accepts(SignalData) and nwb.accepts(ClusterData) and not WRITERS["CSV"].accepts(SpikeData)
    try:
        WRITERS["CSV"].check(clusters())
        raise AssertionError("CSV must refuse clusters")
    except TypeError as e:
        assert "CSV" in str(e) and "Clusters" in str(e)


def test_existing_readers_keep_their_extensions():
    expected = {"a.rhs": "Intan RHS", "a.ns5": "Blackrock NSx", "a.smr": "Spike2 SMR", "a.tsq": "TDT block",
                "a.csv": "CSV", "a.npz": "NIMS data", "a.nwb": "NWB", "a.mat": "MATLAB", "a.dat": "Binary .dat",
                "a.edf": "EDF", "a.vhdr": "BrainVision", "a.fif": "MNE FIF", "a.rhd": "Intan RHD",
                "a.abf": "Axon ABF", "a.oebin": "Open Ephys binary", "a.plx": "Plexon"}
    for path, name in expected.items():
        assert find_reader(path).name == name, (path, find_reader(path).name)
    assert find_reader("a.oebin").folder and find_reader("a.ncs").folder
    assert all(spec.probe is not None for spec in READERS.values()), [s.name for s in READERS.values() if not s.probe]


# --- round trips --------------------------------------------------------------------
def test_nwb_roundtrip_signal():
    x = signal()
    with tempfile.TemporaryDirectory() as tmp:
        p = write(x, os.path.join(tmp, "rec"), format="NWB")
        assert p.endswith(".nwb")
        spec, y = read(p)
        assert spec.name == "NWB"
        assert_same_signal(x, y)
        assert y.channel_names == x.channel_names and y.history == x.history
        assert y.header["rec"] == "x" and y.header["original_source"]["format"] == "rhs"
        assert y.source["format"] == "nwb"
        assert_probe_matches(p, y)
        # standard NWB: pynwb sees an ElectricalSeries in volts and the invalid_times table
        from pynwb import NWBHDF5IO
        with NWBHDF5IO(p, "r") as io:
            nwb = io.read()
            es = nwb.processing["ecephys"]["FilteredEphys"].electrical_series["ElectricalSeries"]
            assert es.conversion == 1e-6 and es.rate == 1000.0 and es.starting_time == 2.5
            np.testing.assert_allclose(es.data[:5, 0] * es.conversion, x.data[0, :5] * 1e-6)
            assert len(nwb.invalid_times) == 2
            assert list(nwb.electrodes["bad_channel"].data[:]) == [False, False, True, False]


def test_nwb_raw_signal_goes_to_acquisition():
    x = signal()
    x.history = []
    with tempfile.TemporaryDirectory() as tmp:
        p = write(x, os.path.join(tmp, "raw.nwb"))
        import h5py
        with h5py.File(p, "r") as f:
            assert "acquisition/ElectricalSeries/data" in f
        assert_same_signal(x, read(p)[1])


def test_nwb_roundtrip_clusters_and_units_table():
    c = clusters()
    c.metrics[0]["group"] = "good"                 # curation labels → the units table's "quality" column
    c.metrics.append({"channel": 2, "label": 1, "n": 7, "group": "noise"})
    with tempfile.TemporaryDirectory() as tmp:
        p = write(c, os.path.join(tmp, "units.nwb"))
        _, y = read(p)
        assert isinstance(y, ClusterData)
        for k in ("waveforms", "spike_channel", "peak_index", "labels", "features"):
            np.testing.assert_array_equal(getattr(y, k), getattr(c, k))
        assert y.metrics == c.metrics and y.pre == 10 and y.t0 == 0.5 and y.bad_intervals == [[1.0, 2.0]]
        from pynwb import NWBHDF5IO
        with NWBHDF5IO(p, "r") as io:
            units = io.read().units.to_dataframe()
        n_units = sum(len({int(v) for v in c.labels[c.spike_channel == ch] if v >= 0}) for ch in (1, 2))
        assert len(units) == n_units and set(units["channel_id"]) == {1, 2}
        quality = sorted(units["quality"])
        assert quality.count("good") == 1 and quality.count("noise") == 1 and set(quality) <= {"good", "noise",
                                                                                             "unsorted"}
        # a foreign NWB with only the units table still loads (as clusters, one per unit)
        import h5py
        with h5py.File(p, "a") as f:
            del f["scratch"]
        _, z = read(p)
        assert isinstance(z, ClusterData) and z.n_spikes == int((c.labels >= 0).sum()) and len(z.metrics) == n_units
        assert sorted(m.get("group", "unsorted") for m in z.metrics) == quality         # labels read back


def test_mat_roundtrip_v5_and_v73():
    x, c = signal(), clusters()
    with tempfile.TemporaryDirectory() as tmp:
        for version in ("auto", "7.3"):
            p = write(x, os.path.join(tmp, f"sig{version}"), format="MATLAB .mat", version=version)
            _, y = read(p)
            assert_same_signal(x, y)
            assert y.channel_names == x.channel_names and y.history == x.history
            assert_probe_matches(p, y)
            p = write(c, os.path.join(tmp, f"cl{version}.mat"), version=version)
            _, z = read(p)
            assert isinstance(z, ClusterData) and z.metrics == c.metrics
            np.testing.assert_array_equal(z.waveforms, c.waveforms)
            np.testing.assert_array_equal(z.labels, c.labels)
        # MATLAB users see plain variables
        from scipy.io import loadmat
        m = loadmat(os.path.join(tmp, "sigauto.mat"))
        assert m["data"].shape == (4, 12000) and float(m["fs"][0, 0]) == 1000.0
        assert m["bad_intervals"].shape == (2, 2)


def test_mat_roundtrip_types_without_header():
    """Events and tables have no `header` field: reading them back used to fail."""
    import pandas as pd
    ev = EventData(times=np.array([0.5, 1.25]), labels=["stim", "sham"], durations=np.array([0.0, 0.1]))
    tb = TableData(df=pd.DataFrame({"group": ["A", "B", "A"], "value": [1.0, 2.5, 3.0]}))
    with tempfile.TemporaryDirectory() as tmp:
        for version in ("auto", "7.3"):
            _, e = read(write(ev, os.path.join(tmp, f"ev{version}.mat"), version=version))
            assert isinstance(e, EventData) and e.labels == ev.labels
            np.testing.assert_array_equal(e.times, ev.times)
            np.testing.assert_array_equal(e.durations, ev.durations)
            _, t = read(write(tb, os.path.join(tmp, f"tb{version}.mat"), version=version))
            assert isinstance(t, TableData) and t.df.astype(object).equals(tb.df.astype(object))
            assert e.source["format"] == t.source["format"] == "mat"


def test_mat_generic_matrix_and_rate():
    from scipy.io import savemat
    rng = np.random.default_rng(0)
    data = rng.normal(size=(3, 5000)).astype(np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "intan_export.mat")
        names = np.empty((1, 3), dtype=object)
        names[0, :] = ["A-000", "A-001", "A-002"]
        savemat(p, {"amplifier_data": data, "sample_rate": 20000.0, "t": 10 + np.arange(5000) / 20000.0,
                    "channel_names": names})
        _, y = read(p)
        np.testing.assert_array_equal(y.data, data)
        assert y.fs == 20000.0 and abs(y.t0 - 10) < 1e-9 and y.channel_names == ["A-000", "A-001", "A-002"]
        assert_probe_matches(p, y)
        p2 = os.path.join(tmp, "rows.mat")  # samples on rows, rate from the time vector only
        savemat(p2, {"X": data.T.copy(), "time": np.arange(5000) / 500.0})
        _, y2 = read(p2)
        np.testing.assert_array_equal(y2.data, data)
        assert abs(y2.fs - 500.0) < 1e-6


def test_binary_dat_roundtrip_and_sidecar():
    x = signal()
    with tempfile.TemporaryDirectory() as tmp:
        p = write(x, os.path.join(tmp, "rec.dat"))
        with open(os.path.join(tmp, "rec.json"), encoding="utf-8") as fh:
            side = json.load(fh)
        assert side["dtype"] == "int16" and side["gain_to_uV"] == 0.195 and side["num_channels"] == 4
        raw = np.fromfile(p, "<i2").reshape(-1, 4)  # time x channels, Kilosort layout
        np.testing.assert_allclose(raw[:, 1] * 0.195, x.data[1], atol=0.0976)
        _, y = read(p)
        assert_same_signal(x, y, atol=0.0976)
        assert y.channel_names == x.channel_names and y.history == x.history
        assert_probe_matches(p, y)
        p = write(x, os.path.join(tmp, "f.dat"), dtype="float32")
        assert_same_signal(x, read(p)[1])
        big = x.derive(x.data * 1000)  # beyond int16 at 0.195 µV/bit: gain adapts, no clipping
        _, yb = read(write(big, os.path.join(tmp, "big.dat")))
        np.testing.assert_allclose(yb.data, big.data, atol=np.abs(big.data).max() / 32767)
        # Kilosort params.py instead of the JSON sidecar
        ks = os.path.join(tmp, "ks")
        os.makedirs(ks)
        (x.data[:, :100].T / 0.195).round().astype("<i2").tofile(os.path.join(ks, "temp_wh.dat"))
        with open(os.path.join(ks, "params.py"), "w") as fh:
            fh.write("dat_path = 'temp_wh.dat'\nn_channels_dat = 4\ndtype = 'int16'\noffset = 0\nsample_rate = 30000.\n")
        _, k = read(os.path.join(ks, "temp_wh.dat"))
        assert k.fs == 30000.0 and k.data.shape == (4, 100)


def test_csv_roundtrip():
    x = signal(n=3000)
    with tempfile.TemporaryDirectory() as tmp:
        p = write(x, os.path.join(tmp, "small.csv"))
        _, y = read(p)
        assert_same_signal(x, y, marks=False)  # CSV has no room for marks
        assert_probe_matches(p, y)
        try:
            WRITERS["CSV"].write(x, os.path.join(tmp, "big.csv"), max_values=1000)
            raise AssertionError("CSV must refuse large data")
        except ValueError as e:
            assert "too large" in str(e)


def test_csv_with_text_columns_opens():
    """A CSV with a text column (pandas 3 reads it as StringDtype) keeps its number columns as channels."""
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "table.csv")
        with open(p, "w", encoding="utf-8") as fh:
            fh.write("group,value,ok,other\nA,1.5,True,2\nB,2.5,False,3\nA,3.5,True,4\n")
        _, y = read(p)
        assert y.data.shape == (2, 3)                   # value, other (text and True/False left out)
        np.testing.assert_allclose(y.data[0], [1.5, 2.5, 3.5])
        assert READERS["CSV"].probe(p)["summary"]["channels"] == 2


def test_edf_roundtrip():
    x = signal(n=10_500)
    with tempfile.TemporaryDirectory() as tmp:
        p = write(x, os.path.join(tmp, "rec.edf"))
        spec, y = read(p)
        assert spec.name == "EDF" and y.fs == x.fs and y.channel_names == ["a", "b", "ch5", "d"]
        step = (x.data.max(axis=1) - x.data.min(axis=1)) / 65535
        n = x.n_samples
        assert np.all(np.abs(y.data[:, :n] - x.data).max(axis=1) <= step * 0.51 + 1e-3)
        assert y.n_samples == 11_000  # last 1 s record zero-padded
        # EDF has no t0: marks keep their position relative to the start
        assert y.bad_intervals == [[a - x.t0, b - x.t0] for a, b in x.bad_intervals]
        assert_probe_matches(p, y)


def test_fif_roundtrip():
    x = signal()
    with tempfile.TemporaryDirectory() as tmp:
        p = write(x, os.path.join(tmp, "rec_raw.fif"))
        spec, y = read(p)
        assert spec.name == "MNE FIF"
        assert_same_signal(x, y, atol=1e-4)
        assert y.history == x.history and y.channel_names == x.channel_names
        assert_probe_matches(p, y)


def test_npz_writer_is_lossless():
    x, c = signal(), clusters()
    with tempfile.TemporaryDirectory() as tmp:
        y = DataObject.load(write(x, os.path.join(tmp, "a"), format="NIMS .npz"))
        assert_same_signal(x, y)
        z = DataObject.load(write(c, os.path.join(tmp, "c.npz")))
        np.testing.assert_array_equal(z.labels, c.labels)


# --- probes stay metadata-only ------------------------------------------------------
def test_probes_do_not_read_samples():
    import h5py
    import scipy.io
    x = signal(n_ch=4, n=400_000)
    with tempfile.TemporaryDirectory() as tmp:
        paths = {fmt: write(x, os.path.join(tmp, "p"), format=fmt)
                 for fmt in ("NWB", "MATLAB .mat", "Binary .dat", "MNE FIF", "EDF+")}
        read_sizes, loaded = [], []
        orig_get, orig_load, orig_memmap, orig_fromfile = h5py.Dataset.__getitem__, scipy.io.loadmat, np.memmap, np.fromfile

        def get(self, key):
            out = orig_get(self, key)
            read_sizes.append(np.size(out))
            return out

        def loadmat(path, *a, **kw):
            loaded.append(kw.get("variable_names"))
            return orig_load(path, *a, **kw)

        def forbidden(*a, **kw):
            raise AssertionError("probe read the samples")

        h5py.Dataset.__getitem__ = get
        scipy.io.loadmat = loadmat
        np.memmap = np.fromfile = forbidden
        try:
            infos = {fmt: find_reader(p).probe(p) for fmt, p in paths.items()}
        finally:
            h5py.Dataset.__getitem__, scipy.io.loadmat, np.memmap, np.fromfile = orig_get, orig_load, orig_memmap, orig_fromfile
        assert max(read_sizes) < 1000  # NWB: shapes/attributes and small tables only
        assert all(names and "data" not in names for names in loaded)  # MAT: only nims_meta was loaded
        for fmt, info in infos.items():
            assert info["summary"]["channels"] == 4 and info["summary"]["fs"] == "1000 Hz", fmt
            assert info["summary"]["length"] in ("6.67 min", "6.68 min"), (fmt, info["summary"])
        # DataNode shows the probe summary and keeps the samples on disk until needed
        node = DataNode(path=paths["NWB"])
        node.probe()
        assert node.data is None and node.kind == "signal" and node.summary()["channels"] == 4
        assert node.outputs()["out"] is SignalData


def test_csv_probe_counts_rows_without_parsing():
    x = signal(n=2000)
    with tempfile.TemporaryDirectory() as tmp:
        p = write(x, os.path.join(tmp, "t.csv"))
        info = find_reader(p).probe(p)
        assert info["header"]["samples"] == 2000 and info["summary"]["fs"] == "1000 Hz"


# --- Save block formats ---------------------------------------------------------------
def _save_graph(tmp, fmt, path_name="out/conv"):
    src = os.path.join(tmp, "raw.npz")
    signal().save(src)
    g = Graph()
    d = g.add_node(DataNode(path=src))
    sv = g.add_node(SinkNode("save", path=os.path.join(tmp, path_name), format=fmt))
    g.connect(d, "out", sv, "in")
    return g, d, sv


def test_save_block_writes_nwb_and_is_reused():
    with tempfile.TemporaryDirectory() as tmp:
        g, d, sv = _save_graph(tmp, "NWB")
        assert Engine(log=lambda *_: None).run(g) == []
        assert sv.state == DONE and sv.path.endswith(".nwb") and os.path.exists(sv.path)
        assert sv.details()["file format"] == "NWB"
        ws = Workspace(g, os.path.join(tmp, "w.nimsws"))
        ws.save()
        g2 = Workspace.load(ws.path).graph
        sv2 = g2.nodes[sv.id]
        assert sv2.format == "NWB" and sv2.state == DONE and sv2.result is None
        y = sv2.load_saved()  # read back through the NWB reader
        assert isinstance(y, SignalData)
        assert_same_signal(signal(), y)
        # a downstream block uses the saved file without reloading the raw data
        ram = g2.add_node(SinkNode("ram"))
        g2.connect(sv2, "out", ram, "in")
        sv2.result = None
        assert Engine(log=lambda *_: None).run(g2, [ram]) == []
        assert g2.nodes[d.id].data is None and ram.state == DONE
        assert_same_signal(signal(), ram.result)


def test_save_block_format_change_rewrites():
    with tempfile.TemporaryDirectory() as tmp:
        g, d, sv = _save_graph(tmp, "NIMS .npz")
        eng = Engine(log=lambda *_: None)
        eng.run(g)
        assert sv.path.endswith(".npz") and sv.result_fp is not None
        sv.format = "MATLAB .mat"
        sv.path = WRITERS["MATLAB .mat"].with_extension(sv.path)
        assert sv.result_fp is None  # changing format/path means the file must be written again
        sv.set_state(STALE)
        assert eng.run(g) == []
        assert sv.path.endswith(".mat") and os.path.exists(sv.path)
        assert_same_signal(signal(), read(sv.path)[1])


def test_save_block_rejects_incompatible_type_clearly():
    with tempfile.TemporaryDirectory() as tmp:
        sv = SinkNode("save", path=os.path.join(tmp, "x"), format="CSV")
        try:
            sv.store(clusters())
            raise AssertionError("expected a TypeError")
        except TypeError as e:
            assert "CSV cannot store Clusters" in str(e)
        assert sv.result is None and not os.path.exists(sv.path + ".csv")


# --- convert() -------------------------------------------------------------------
def test_convert_utility_and_cli():
    from nims.framework.io.convert import convert, main
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "raw.npz")
        signal().save(src)
        out = convert(src, os.path.join(tmp, "a.nwb"))
        assert out.endswith("a.nwb")
        assert_same_signal(signal(), read(out)[1])
        out = convert(out, os.path.join(tmp, "b"), format="Binary .dat", dtype="float32")
        assert_same_signal(signal(), read(out)[1])
        os.makedirs(os.path.join(tmp, "batch"))
        with contextlib.redirect_stdout(io.StringIO()) as log:
            assert main([src, out, os.path.join(tmp, "batch")]) == 0  # several inputs -> NWB in a folder
        assert log.getvalue().count("->") == 2
        assert sorted(os.listdir(os.path.join(tmp, "batch"))) == ["b.nwb", "raw.nwb"]


# --- Blackrock NSx -----------------------------------------------------------------
def write_nsx(path, counts, ts0=48_000, fs=30_000, analog=(-8191, 8191), digital=(-32764, 32764)):
    """Minimal NSx 2.3 file: one data packet starting at a nonzero NSP timestamp."""
    import struct
    n_ch, n = counts.shape
    with open(path, "wb") as fh:
        fh.write(b"NEURALCD" + bytes([2, 3]) + struct.pack("<I", 314 + 66 * n_ch) + b"30 kS/s".ljust(16, b"\0"))
        fh.write(b"\0" * 256 + struct.pack("<II", 30_000 // fs, 30_000) + struct.pack("<8H", 2026, 11, 4, 6, 0, 0, 0, 0))
        fh.write(struct.pack("<I", n_ch))
        for i in range(n_ch):
            fh.write(b"CC" + struct.pack("<H", i + 1) + f"chan{i + 1}".encode().ljust(16, b"\0") + bytes([1, i + 1]))
            fh.write(struct.pack("<hhhh", digital[0], digital[1], analog[0], analog[1]) + b"uV".ljust(16, b"\0"))
            fh.write(b"\0" * 20)
        fh.write(bytes([1]) + struct.pack("<II", ts0, n) + counts.T.astype("<i2").tobytes())


def test_blackrock_nsx_scales_to_uv_and_keeps_start_time():
    from nims.modules.reader.blackrock_nsx import _read_brpylib, read_nsx
    counts = np.random.default_rng(0).integers(-4000, 4000, size=(3, 600)).astype(np.int16)
    want = counts / 4.0                     # analog ±8191 µV over digital ±32764
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "rec.ns5")
        write_nsx(p, counts)
        assert find_reader(p).name == "Blackrock NSx"
        readers = [read_nsx]
        if importlib.util.find_spec("brpylib") is not None:
            readers.append(_read_brpylib)
        for rd in readers:
            with contextlib.redirect_stdout(io.StringIO()):
                x = rd(p)
            assert x.data.shape == (3, 600) and x.fs == 30_000.0, rd.__name__
            assert np.allclose(x.data, want, atol=1e-3), rd.__name__
            assert abs(x.t0 - 1.6) < 1e-9 and x.channel_names == ["chan1", "chan2", "chan3"], rd.__name__


# --- a signal still in its file (large recordings): NWB and .dat write it part by part ----------------------
def test_streaming_writers_write_a_signal_in_its_file_part_by_part_with_the_same_result():
    from nims.framework.core.registry import PROCESSORS
    from nims.framework.datatype.lazy import LazyArray
    from tests.helpers.in_file import in_file
    spec = PROCESSORS["Re-reference"]
    x = signal(n_ch=4, n=50_000)
    whole = spec.run(spec.params_cls(), {"in": x})["out"]
    with in_file(x, piece_bytes=4 * 4 * 3000) as y, tempfile.TemporaryDirectory() as tmp:
        lazy = spec.run(spec.params_cls(), {"in": y})["out"]
        assert isinstance(lazy.data, LazyArray)
        never_whole = LazyArray.__array__
        LazyArray.__array__ = lambda self, *a, **k: (_ for _ in ()).throw(AssertionError("read whole"))
        try:
            for fmt in ("Binary .dat", "NWB"):
                a = write(lazy, os.path.join(tmp, f"parts_{fmt[:3]}"), format=fmt)
                b = write(whole, os.path.join(tmp, f"whole_{fmt[:3]}"), format=fmt)
                if fmt == "Binary .dat":
                    assert open(a, "rb").read() == open(b, "rb").read()
                else:
                    from nims.framework.core.registry import READERS
                    LazyArray.__array__ = never_whole
                    np.testing.assert_array_equal(np.asarray(READERS["NWB"].func(a).data),
                                                  np.asarray(READERS["NWB"].func(b).data))
        finally:
            LazyArray.__array__ = never_whole
            from nims.framework.datatype.lazy import close_files
            close_files()


def test_a_save_that_stops_half_way_leaves_the_old_file_and_nothing_half_written():
    """Writers write in a staging folder next to the target and the files are moved in only at the end: a writer
    that fails half way leaves the file saved before as it was, no staging folder, nothing under the target name."""
    import tempfile
    from nims.framework.io import writer_registry as W
    calls = []

    def half(obj, path):
        with open(path, "wb") as f:
            f.write(b"half")
        calls.append(path)
        raise RuntimeError("stopped")

    W.WRITERS["_Half"] = W.WriterSpec(name="_Half", func=half, extension="half")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "rec.half")
            with open(target, "wb") as f:
                f.write(b"saved before")
            try:
                W.write(SignalData(data=np.zeros((1, 3), np.float32), fs=1.0, channels=[1]), target, format="_Half")
                raise AssertionError("expected the error")
            except RuntimeError:
                pass
            assert open(target, "rb").read() == b"saved before" and calls and calls[0] != target
            assert os.listdir(tmp) == ["rec.half"]
            # a writer that writes a file beside the main one: both arrive
            dat = W.write(SignalData(data=np.ones((2, 50), np.float32), fs=100.0, channels=[1, 2]),
                          os.path.join(tmp, "x.dat"))
            assert sorted(os.listdir(tmp)) == ["rec.half", "x.dat", "x.json"] and os.path.basename(dat) == "x.dat"
    finally:
        del W.WRITERS["_Half"]


def test_a_folder_target_with_a_trailing_separator_is_that_folder():
    import tempfile
    from nims.framework.io import writer_registry as W

    def folder_writer(obj, path):
        os.makedirs(path)
        with open(os.path.join(path, "inside.txt"), "w") as f:
            f.write("x")

    W.WRITERS["_Folder"] = W.WriterSpec(name="_Folder", func=folder_writer, extension="fold")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "out.fold") + os.sep
            W.write(SignalData(data=np.zeros((1, 3), np.float32), fs=1.0, channels=[1]), target, format="_Folder")
            assert os.listdir(tmp) == ["out.fold"] and os.listdir(os.path.join(tmp, "out.fold")) == ["inside.txt"]
    finally:
        del W.WRITERS["_Folder"]
