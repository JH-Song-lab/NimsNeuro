"""Spike2 files whose channels have different sampling rates: one signal per rate (known answers on a stand-in for
neo's Spike2 reader), one data block output per rate that links, runs, saves and reopens, and the way back to one
signal (Resample → Stitch (channels))."""
import os
import tempfile

import numpy as np

import nims.modules.reader.spike2_smr as smr
from nims.framework.core import load_plugins
from nims.framework.datatype import SignalData
from nims.framework.datatype.lazy import close_files
from nims.framework.graph import memory
from nims.framework.graph import model as M
from nims.framework.graph.engine import Engine
from nims.framework.graph.serialize import Workspace

load_plugins()


class FakeSpike2:
    """Stand-in for neo's Spike2RawIO (one stream per channel): channel c's raw sample k is 1000·c + k."""

    def __init__(self, chans):   # [(name, fs, t_start, n_samples, gain)]
        self.chans = chans
        dtype = [("name", "U20"), ("units", "U5"), ("gain", "f8"), ("id", "U5")]
        self.header = {"signal_channels": np.array([(n, "uV", g, str(i)) for i, (n, _fs, _t, _n, g)
                                                    in enumerate(chans)], dtype=dtype)}

    def get_signal_sampling_rate(self, stream_index):
        return self.chans[stream_index][1]

    def get_signal_t_start(self, block_index, seg_index, stream_index):
        return self.chans[stream_index][2]

    def get_signal_size(self, block_index, seg_index, stream_index):
        return self.chans[stream_index][3]

    def get_analogsignal_chunk(self, block_index, seg_index, i_start, i_stop, stream_index):
        return (1000 * stream_index + np.arange(i_start, i_stop, dtype=np.float64))[:, None]


MIXED = [("EMG", 5000.0, 0.0, 50_000, 0.5),       # 10 s at 5 kHz
         ("LFP1", 1000.0, 0.0, 10_000, 2.0),      # 10 s at 1 kHz
         ("LFP2", 1000.0, 0.0, 10_000, 1.0),
         ("LFP3", 1000.0, 0.5, 9_000, 1.0)]       # starts 0.5 s later, ends 0.5 s earlier


def _with(chans, fn):
    real = smr._open
    smr._open = lambda path: FakeSpike2(chans)
    try:
        return fn()
    finally:
        smr._open = real


def _file(folder) -> str:
    path = os.path.join(folder, "rec.smr")
    open(path, "wb").close()
    return path


def test_one_signal_per_sampling_rate():
    with tempfile.TemporaryDirectory() as tmp:
        try:
            _one_signal_per_sampling_rate(_file(tmp))
        finally:
            close_files()


def _one_signal_per_sampling_rate(path):
    out = _with(MIXED, lambda: smr.read_smr(path))
    assert list(out) == ["5000 Hz", "1000 Hz"]
    emg, lfp = out["5000 Hz"], out["1000 Hz"]
    assert emg.fs == 5000.0 and emg.channels == [1] and emg.channel_names == ["EMG"] and emg.n_samples == 50_000
    assert np.allclose(emg.data[0, [0, 49_999]], [0, 49_999 * 0.5])
    # the 1 kHz channels are cut to the 0.5–9.5 s they all cover
    assert lfp.fs == 1000.0 and lfp.channels == [2, 3, 4] and lfp.t0 == 0.5 and lfp.n_samples == 9_000
    assert np.allclose(lfp.data[:, 0], [(1000 + 500) * 2.0, 2000 + 500, 3000 + 0])
    single = _with([c for c in MIXED if c[1] == 1000.0][:2], lambda: smr.read_smr(path))
    assert isinstance(single, SignalData) and single.channels == [1, 2] and single.n_samples == 10_000


def test_data_block_gives_one_output_per_rate_that_links_runs_and_reopens():
    with tempfile.TemporaryDirectory() as tmp:
        path = _file(tmp)

        def check():
            ws = Workspace(path=os.path.join(tmp, "w.nimsws"))
            d = ws.graph.add_node(M.DataNode(path=path))
            d.probe()
            assert list(d.outputs()) == ["5000 Hz", "1000 Hz"]
            assert all(t is SignalData for t in d.outputs().values())
            assert d.summary()["outputs"] == "5000 Hz: 1 ch · 1000 Hz: 3 ch"
            ram = ws.graph.add_node(M.SinkNode("ram"))
            ws.graph.connect(d, "1000 Hz", ram, "in")
            assert Engine(log=lambda m: None).run(ws.graph) == []
            assert ram.result.fs == 1000.0 and ram.result.channels == [2, 3, 4]
            assert memory.held_bytes(ws.graph, [d]) == (50_000 + 3 * 9_000) * 4   # both outputs are counted
            ws.save()
            back = Workspace.load(ws.path)
            d2 = next(n for n in back.graph.nodes.values() if isinstance(n, M.DataNode))
            assert list(d2.outputs()) == ["5000 Hz", "1000 Hz"] and len(back.graph.links) == 1   # link kept
        _with(MIXED, check)


def test_resample_and_stitch_put_the_rates_back_together():
    with tempfile.TemporaryDirectory() as tmp:
        path = _file(tmp)

        def check():
            g = M.Graph()
            d = g.add_node(M.DataNode(path=path))
            d.probe()
            rs = g.add_node(M.ProcessorNode("Resample", {"target_fs": 1000.0}))
            st = g.add_node(M.ProcessorNode("Stitch (channels)"))
            ram = g.add_node(M.SinkNode("ram"))
            g.connect(d, "5000 Hz", rs, "in")
            g.connect(rs, "out", st, "in1")
            g.connect(d, "1000 Hz", st, "in2")
            g.connect(st, "out", ram, "in")
            assert Engine(log=lambda m: None).run(g) == []
            assert ram.result.fs == 1000.0 and ram.result.n_channels == 4
        _with(MIXED, check)
