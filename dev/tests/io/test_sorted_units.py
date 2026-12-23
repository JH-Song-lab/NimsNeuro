"""Readers C: units sorted in the recorder become the data block's second output "units" (Clusters): numbered within
their channel, the recorder's unit number and noise unit in the metrics, one wire per tetrode, spike times on the
signal's clock. Checked on stand-ins with known contents, an NWB file with a signal and a units table (written
here with pynwb) and, when testdata/ is there, the public example files."""
import datetime
import os
import tempfile
import uuid

import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core.registry import find_reader
from nims.framework.datatype import ClusterData, DataObject, SignalData
from nims.modlib.internal.io.sorted_units import Unit, clusters_from_units, neo_unit_count, neo_units

load_plugins()
TMP = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
TESTDATA = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "testdata")


def wave(peak, n=8, at=3):
    w = np.zeros(n, np.float32)
    w[at] = peak
    return w


def test_units_numbered_within_their_channel_with_recorder_numbers_and_noise():
    units = [Unit(channel=3, unit=255, times=np.array([0.5]), waveforms=np.array([wave(-10)]), wf_fs=1000.0),
             Unit(channel=3, unit=1, times=np.array([0.2, 0.9]), waveforms=np.array([wave(-50), wave(-60)]),
                  wf_fs=1000.0),
             Unit(channel="TT1", unit=0, times=np.array([0.4]), waveforms=np.array([wave(-30)]), wf_fs=1000.0)]
    c = clusters_from_units(units, 30000.0, "test", noise_units=(255,))
    assert isinstance(c, ClusterData) and c.fs == 1000.0 and c.pre == 3 and c.post == 5
    assert list(c.peak_times) == [0.2, 0.4, 0.5, 0.9]
    assert list(c.spike_channel) == [3, 4, 3, 3] and list(c.labels) == [0, 0, 1, 0]  # "TT1" -> next free id 4
    m = {(x["channel"], x["label"]): x for x in c.metrics}
    assert m[(3, 0)]["unit"] == 1 and m[(3, 1)]["unit"] == 255 and m[(3, 1)]["group"] == "noise"
    assert m[(4, 0)]["electrode"] == "TT1" and c.group_of(3, 1) == "noise"
    assert np.allclose(c.waveforms[:, 3], [-50, -30, -10, -60])
    path = os.path.join(TMP.name, "units.npz")
    c.save(path)  # integer channels: a NIMS file needs no pickled objects
    assert list(DataObject.load(path).spike_channel) == [3, 4, 3, 3]


def test_tetrode_wire_with_the_largest_waveform_and_mismatched_waveforms():
    tetrode = np.zeros((2, 4, 8), np.float32)
    tetrode[:, 2, 3] = -80  # wire 3 carries the spike
    tetrode[:, 0, 3] = -5
    c = clusters_from_units([Unit(channel=1, unit=0, times=np.array([1.0, 2.0]), waveforms=tetrode, wf_fs=1000.0)],
                            None, "test")
    assert np.allclose(c.waveforms[:, 3], -80)
    mixed = [Unit(channel=1, unit=0, times=np.array([1.0]), waveforms=np.zeros((1, 8)), wf_fs=1000.0),
             Unit(channel=2, unit=0, times=np.array([1.5]), waveforms=np.zeros((1, 12)), wf_fs=1000.0)]
    c = clusters_from_units(mixed, 30000.0, "test")
    assert c.waveforms.shape == (2, 0) and c.fs == 30000.0  # spike times only, at the signal's rate
    assert clusters_from_units([], 30000.0, "test") is None


class FakeSpikes:
    """neo rawio stand-in: spike channels (timestamps in ms ticks, raw waveforms)."""

    def __init__(self, channels):
        self.channels = channels  # [(name, id, ticks, raw waveforms (n, wires, samples))]
        self.header = {"spike_channels": np.array(
            [(n, i, "uV", 3, 1000.0) for n, i, *_ in channels],
            dtype=[("name", "U32"), ("id", "U32"), ("wf_units", "U8"), ("wf_left_sweep", "i4"),
                   ("wf_sampling_rate", "f8")])}

    def get_spike_timestamps(self, block_index, seg_index, spike_channel_index, t_start, t_stop):
        return np.asarray(self.channels[spike_channel_index][2])

    def rescale_spike_timestamp(self, ts, dtype):
        return ts.astype(dtype) / 1000.0

    def get_spike_raw_waveforms(self, block_index, seg_index, spike_channel_index, t_start, t_stop):
        return self.channels[spike_channel_index][3]

    def rescale_waveforms_to_float(self, raw, dtype, spike_channel_index):
        return raw.astype(dtype)


def test_neo_units_keep_a_tetrodes_spikes_once():
    w = np.zeros((2, 4, 8), np.float32)
    w[:, 1, 3] = -40
    r = FakeSpikes([("chTT1#40#0", "", [100, 300], w), ("chTT1#41#0", "", [100, 300], w),  # same spikes, other wire
                    ("ch7#255", "", [200], np.zeros((1, 1, 8), np.float32))])
    c = neo_units(r, "test", 30000.0, noise_units=(255,))
    assert list(c.peak_times) == [0.1, 0.2, 0.3] and list(c.spike_channel) == [40, 7, 40]
    assert c.group_of(7, 0) == "noise" and neo_unit_count(r) == 3


def nwb_with_units(path, start=0.0, spikes=([0.1, 0.5], [0.3])):
    from pynwb import NWBHDF5IO, NWBFile
    from pynwb.ecephys import ElectricalSeries
    nwb = NWBFile(session_description="t", identifier=str(uuid.uuid4()),
                  session_start_time=datetime.datetime.now().astimezone())
    dev = nwb.create_device(name="probe")
    grp = nwb.create_electrode_group(name="shank", description="", location="CA1", device=dev)
    for _ in range(2):
        nwb.add_electrode(group=grp, location="CA1")
    region = nwb.create_electrode_table_region([0, 1], "both")
    nwb.add_acquisition(ElectricalSeries(name="ElectricalSeries", data=np.zeros((2000, 2), np.float32),
                                         electrodes=region, rate=1000.0, starting_time=start))
    nwb.add_unit(spike_times=list(spikes[0]), electrodes=[1])
    nwb.add_unit(spike_times=list(spikes[1]), electrodes=[0])
    with NWBHDF5IO(path, "w") as io:
        io.write(nwb)


def test_nwb_signal_and_units_table_give_two_outputs_of_the_data_block():
    from nims.framework.graph.model import DataNode, Graph
    path = os.path.join(TMP.name, "with_units.nwb")
    nwb_with_units(path)
    g = Graph()
    d = g.add_node(DataNode(path))
    d.probe()
    assert set(d.outputs()) == {"out", "units"}  # before loading: the probe announced the port
    d.load()
    out, units = d.values()["out"], d.values()["units"]
    assert isinstance(out, SignalData) and isinstance(units, ClusterData) and d.data is out
    assert units.n_spikes == 3 and np.allclose(units.peak_times, [0.1, 0.3, 0.5])


def test_public_example_files():
    """Real files (testdata/, downloaded): the units output and the probe's spike count."""
    if not os.path.isdir(TESTDATA):
        return
    expect = {  # file: (spikes, units, kept waveform samples)
        "blackrock/version_2_2/events/digital_input_trellis/digital_input_trellis.ns5": (295, 76, 52),
        "spike2/File_spike2_1.smr": (247, 15, 102),
        "neuralynx/cheetah/version_5_6_3/spikes/tetrode_ntt_unsorted/CSC1.ncs": (84, 2, 32),
        "nwb/ecephys_tutorial_v2.5.0.nwb": (195, None, 0),
    }
    for rel, (n, n_units, width) in expect.items():
        path = os.path.join(TESTDATA, *rel.split("/"))
        if not os.path.exists(path):
            continue
        spec = find_reader(path)
        units = spec.func(path)["units"]
        assert units.n_spikes == n and units.waveforms.shape[1] == width, (rel, units.summary())
        assert n_units is None or len(units.metrics) == n_units, rel
        assert spec.probe(path)["outputs"]["units"]["spikes"] == n, rel


def test_nwb_units_count_from_the_recording_start():
    """A recording starting at 100 s: the units' peak_index counts from its start, like spikes cut from it, so
    firing rates use its length and the units go with its signal; spikes before the start are left out."""
    from nims.framework.core.warnings import collect
    from nims.modlib.internal.spike.spike_train import recording_span
    path = os.path.join(TMP.name, "late_units.nwb")
    nwb_with_units(path, start=100.0, spikes=([100.1, 100.5, 99.5], [100.3]))
    with collect() as warned:
        out = find_reader(path).func(path)
    x, units = out["out"], out["units"]
    assert x.t0 == 100.0 and units.t0 == 100.0 and units.n_spikes == 3
    assert np.allclose(units.peak_times, [100.1, 100.3, 100.5]) and np.array_equal(units.peak_index, [100, 300, 500])
    assert recording_span(units) == (100.0, 102.0)
    assert any("before the recording starts" in m for m in warned.messages), warned.messages
    nwb_with_units(path, start=100.0, spikes=([100.1, 103.5], [100.3]))     # units go on after the 2 s recording
    with collect() as warned:
        units = find_reader(path).func(path)["units"]
    assert recording_span(units) == (100.0, 103.501) and any("after the end" in m for m in warned.messages)
