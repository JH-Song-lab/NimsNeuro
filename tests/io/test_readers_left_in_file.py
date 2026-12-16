"""neo / MNE / Spike2 readers leave a recording that does not fit in memory in its file (FileArray) and read it in
parts: the parts are exactly the samples of reading the whole file the way these readers used to (known answer
computed here straight from neo / MNE), and a small recording is still read at once."""
import os
import pickle

import numpy as np

from nims.framework.core import load_plugins, memory_guard
from nims.framework.core.registry import find_reader
from nims.framework.datatype import SignalData
from nims.framework.datatype.lazy import FileArray, close_files

load_plugins()
ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "testdata")

NEO = [  # (path, rawio class, folder)
    ("intan/intan_rhd_test_1.rhd", "IntanRawIO", False),
    ("neuralynx/cheetah/version_5_6_3/spikes/tetrode_ntt_unsorted/CSC1.ncs", "NeuralynxRawIO", True),
    ("openephysbinary/v0.4.4.1_with_spikes/experiment1/recording1/structure.oebin", "OpenEphysBinaryRawIO", True),
    ("spikeglx/NP2_with_sync/all_chan_g0_imec0/all_chan_g0_t0.imec0.ap.meta", "SpikeGLXRawIO", True),
]
MNE = ["brainvision/File_brainvision_1.vhdr", "edf/metadata_annotations/full_metadata.edf",
       "eeglab/continuous/one_file/continuous_eeg.set",
       "blackrock/version_2_2/events/digital_input_trellis/digital_input_trellis.ns5"]
SMR = ["spike2/File_spike2_1.smr", "spike2/multi_sampling.smr"]


def _path(rel):
    return os.path.normpath(os.path.join(ROOT, rel))


def _neo_whole(rel, cls_name, folder):
    """The whole main stream, read and scaled as neo_read used to (one chunk, float32 × µV factor)."""
    from nims.modlib.internal.io.neo_io import _stream_layout, open_rawio, pick_stream, unit_scale
    r = open_rawio(cls_name, _path(rel), folder)
    si = pick_stream(r)
    lay = _stream_layout(r, si)
    raw = r.get_analogsignal_chunk(block_index=0, seg_index=0, i_start=0, i_stop=lay["n"], stream_index=si)
    return r.rescale_signal_raw_to_float(raw, dtype="float32", stream_index=si).T * unit_scale(lay["units"])[:, None]


def _mne_whole(rel):
    from nims.modlib.internal.io.mne_io import _layout, open_raw
    raw = open_raw(_path(rel))
    lay = _layout(raw)
    out = np.empty((lay["n_ch"], lay["n"]), np.float32)
    out[:] = raw.get_data() * lay["scale"][:, None]
    return out


def _smr_whole(rel):
    """Every rate group: each channel from its own stream, cut to the common span, × gain (as _signal used to)."""
    from nims.modlib.internal.io.neo_io import UNIT_TO_UV
    from nims.modules.reader.spike2_smr import _open, _span, rate_groups
    r = _open(_path(rel))
    sig = r.header["signal_channels"]
    out = []
    for fs, chans in rate_groups(r):
        _t0, skip, n = _span(r, chans, fs)
        d = np.empty((len(chans), n), np.float32)
        for row, (c, k) in enumerate(zip(chans, skip)):
            to_uv = UNIT_TO_UV.get(str(sig[c]["units"]).strip().lower(), 1.0)   # voltages in µV
            d[row] = r.get_analogsignal_chunk(0, 0, k, k + n, stream_index=c).ravel() * (float(sig[c]["gain"]) * to_uv)
        out.append(d)
    return out


def _signals(value):
    if isinstance(value, SignalData):
        return [value]
    return [v for k, v in value.items() if isinstance(v, SignalData) and k != "units"]


def _check(rel, whole: list):
    path = _path(rel)
    read = find_reader(path).func
    try:
        small = _signals(read(path))
        with memory_guard.pretend(free=0):
            lazy = _signals(read(path))
        for x, y, ref in zip(small, lazy, whole):
            assert isinstance(x.data, np.ndarray), rel                      # fits: read at once, as before
            assert isinstance(y.data, FileArray) and y.data.shape == ref.shape, rel
            np.testing.assert_array_equal(x.data, ref, err_msg=rel)
            n_ch, n = ref.shape
            rows = [n_ch - 1, 0] if n_ch > 1 else [0]
            a, b = n // 3, n // 3 + min(n - n // 3, 777)
            np.testing.assert_array_equal(y.data[rows, a:b], ref[rows, a:b], err_msg=rel)
            np.testing.assert_array_equal(np.asarray(pickle.loads(pickle.dumps(y.data.view(start=a, stop=b)))),
                                          ref[:, a:b], err_msg=rel)                   # what a worker process gets
            np.testing.assert_array_equal(np.asarray(y.data), ref, err_msg=rel)
    finally:
        close_files()


def test_neo_formats_left_in_file_read_the_same_samples():
    for rel, cls_name, folder in NEO:
        _check(rel, [_neo_whole(rel, cls_name, folder)])


def test_mne_formats_and_blackrock_left_in_file_read_the_same_samples():
    for rel in MNE:
        _check(rel, [_mne_whole(rel)])


def test_spike2_rate_groups_left_in_file_read_the_same_samples():
    for rel in SMR:
        _check(rel, _smr_whole(rel))


def test_a_blackrock_file_mne_cannot_read_falls_back_to_brpylib():
    """MNE opens the header of a .ns2 whose last data block is cut but fails on its samples: the reader still falls
    back to brpylib (it reads both ends of the file at once instead of leaving the failure for later)."""
    import importlib.util
    import tempfile
    if importlib.util.find_spec("brpylib") is None:
        return
    from nims.modules.reader.blackrock_nsx import _read_brpylib
    src = _path("blackrock/version_2_3/time_structure/three_data_blocks/three_data_blocks.ns2")
    with tempfile.TemporaryDirectory() as tmp:
        cut = os.path.join(tmp, "cut.ns2")
        with open(src, "rb") as f, open(cut, "wb") as g:
            g.write(f.read()[:-500])
        try:
            got = find_reader(cut).func(cut)
            x = got["out"] if isinstance(got, dict) else got
            np.testing.assert_array_equal(np.asarray(x.data), np.asarray(_read_brpylib(cut).data))
        finally:
            close_files()
