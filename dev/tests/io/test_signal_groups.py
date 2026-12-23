"""Readers D: a recording's other signal groups are more outputs of the data block (after "out"), their samples left
in the file until read, with the recording's common events (not the events of one channel: the groups have their
own channel numbers). Checked on an Intan block file built here, an NWB file with an LFP series (pynwb) and, when
testdata/ is there, the public example files (Intan RHS / RHD, Blackrock, TDT, SpikeGLX)."""
import contextlib
import datetime
import io
import os
import tempfile
import uuid

import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core.registry import find_reader
from nims.framework.datatype import EventData, SignalData
from nims.framework.datatype.lazy import FileArray
from nims.modules.reader.intan_rhs import group_read_part

load_plugins()
TMP = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
TESTDATA = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "testdata")


def test_intan_group_read_part_reads_across_blocks_in_uv():
    dt = np.dtype([("t", "<i4", (128,)), ("adc", "<u2", (2, 128))])
    blocks = np.zeros(3, dt)
    raw = (32768 + np.arange(2 * 384).reshape(2, 384) % 100).astype(np.uint16)  # 2 channels, 3 blocks
    for b in range(3):
        blocks["adc"][b] = raw[:, b * 128:(b + 1) * 128]
    path = os.path.join(TMP.name, "blocks.bin")
    with open(path, "wb") as fh:
        fh.write(b"H" * 40)  # a 40-byte header
        fh.write(blocks.tobytes())
    args = dict(descr=dt.descr, header_bytes=40, n_blocks=3, field="adc", uv=312.5, zero=32768)
    part = group_read_part(path, None, 100, 300, **args)  # over the block edges at 128 and 256
    assert part.shape == (2, 200) and np.allclose(part, 312.5 * (raw[:, 100:300].astype(float) - 32768))
    one = group_read_part(path, [1], 0, 5, **args)
    assert np.allclose(one, 312.5 * (raw[1:, :5].astype(float) - 32768))
    arr = FileArray(path, group_read_part, shape=(2, 384), args=args)
    assert np.allclose(np.asarray(arr), 312.5 * (raw.astype(float) - 32768))


def nwb_with_lfp(path):
    from pynwb import NWBHDF5IO, NWBFile
    from pynwb.ecephys import LFP, ElectricalSeries
    nwb = NWBFile(session_description="t", identifier=str(uuid.uuid4()),
                  session_start_time=datetime.datetime.now().astimezone())
    dev = nwb.create_device(name="probe")
    grp = nwb.create_electrode_group(name="shank", description="", location="CA1", device=dev)
    for _ in range(2):
        nwb.add_electrode(group=grp, location="CA1")
    region = nwb.create_electrode_table_region([0, 1], "both")
    nwb.add_acquisition(ElectricalSeries(name="ElectricalSeries", data=np.ones((3000, 2), np.float32) * 1e-6,
                                         electrodes=region, rate=1000.0, starting_time=0.0))
    ecephys = nwb.create_processing_module(name="ecephys", description="")
    ecephys.add(LFP(electrical_series=ElectricalSeries(name="ElectricalSeries", data=np.full((300, 2), 2e-6, np.float32),
                                                        electrodes=region, rate=100.0, starting_time=0.0)))
    nwb.add_trial(start_time=0.5, stop_time=1.0)
    with NWBHDF5IO(path, "w") as io_:
        io_.write(nwb)


def test_nwb_lfp_series_is_one_more_output_with_the_common_events():
    from nims.framework.graph.model import DataNode, Graph
    path = os.path.join(TMP.name, "lfp.nwb")
    nwb_with_lfp(path)
    d = Graph().add_node(DataNode(path))
    d.probe()
    assert list(d.outputs()) == ["out", "LFP"]  # before loading
    d.load()
    out, lfp = d.values()["out"], d.values()["LFP"]
    assert isinstance(lfp, SignalData) and lfp.fs == 100.0 and lfp.n_samples == 300 and d.data is out
    assert np.allclose(np.asarray(lfp.data), 2.0) and np.allclose(np.asarray(out.data), 1.0)  # µV
    assert lfp.events.labels == out.events.labels == ["trial"]


def test_other_groups_get_common_events_only():
    from nims.modlib.internal.io.neo_io import common_events
    x = SignalData(data=np.zeros((1, 10), np.float32), fs=10.0,
                   events=EventData([0.1, 0.2], labels=["DIN1", "stim"], channels=[None, 5]))
    assert common_events(x).labels == ["DIN1"]


def test_public_example_files():
    """Real files (testdata/, downloaded): the extra outputs, their size and values."""
    if not os.path.isdir(TESTDATA):
        return
    expect = {  # file: {port: (channels, fs)}
        "intan/intan_rhs_test_1.rhs": {"ADC": (3, 30000.0), "DAC": (2, 30000.0)},
        "intan/intan_rhd_test_1.rhd": {"RHD2000 supply voltage": (6, 500.0), "USB board ADC input": (8, 30000.0)},
        "blackrock/version_2_2/events/digital_input_trellis/digital_input_trellis.ns5": {"ns2": (99, 1000.0)},
        "tdt/dataset_1_single_block/ECTest-220207-135355_ECTest_B1.tsq": {"ANIN": (8, 24414.0625)},
        "spikeglx/NP2_with_sync/all_chan_g0_t0.nidq.meta": {"nidq": (2, 25000.0)},
    }
    for rel, ports in expect.items():
        path = os.path.join(TESTDATA, *rel.split("/"))
        if not os.path.exists(path):
            continue
        spec = find_reader(path)
        y = spec.func(path)
        outs = spec.probe(path)["outputs"]
        assert list(y)[0] == "out" and list(outs) == list(y), (rel, list(outs), list(y))
        for port, (n_ch, fs) in ports.items():
            assert y[port].n_channels == n_ch and abs(y[port].fs - fs) < 1e-6, (rel, port, y[port].summary())
    rhs = os.path.join(TESTDATA, "intan", "intan_rhs_test_1.rhs")
    if os.path.exists(rhs):  # the same values as Intan's own loader
        from nims.modlib.external import importrhsutilities as vendor
        with contextlib.redirect_stdout(io.StringIO()):
            ref = vendor.load_file(rhs)[0]
        y = find_reader(rhs).func(rhs)
        assert np.abs(np.asarray(y["ADC"].data) - np.asarray(ref["board_adc_data"]) * 1e6).max() < 1e-3
        assert np.abs(np.asarray(y["DAC"].data) - np.asarray(ref["board_dac_data"]) * 1e6).max() < 1e-3
    rhd = os.path.join(TESTDATA, "intan", "intan_rhd_test_1.rhd")
    if os.path.exists(rhd):  # read from the file in parts (what a large recording does) = read at once
        from nims.modlib.internal.io.neo_io import open_rawio, stream_read_part, unit_scale
        r = open_rawio("IntanRawIO", rhd, False)
        names = [str(s["name"]) for s in r.header["signal_streams"]]
        si = names.index("USB board ADC input channel")
        sig = r.header["signal_channels"]
        scale = unit_scale([str(u) for u in sig[sig["stream_id"] == r.header["signal_streams"][si]["id"]]["units"]])
        whole = np.asarray(find_reader(rhd).func(rhd)["USB board ADC input"].data)
        part = stream_read_part(rhd, [2, 5], 1000, 1100, "IntanRawIO", False, si, scale)
        assert np.array_equal(part, whole[[2, 5], 1000:1100])
