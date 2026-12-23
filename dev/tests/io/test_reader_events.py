"""Readers B: the events each format stores, with their kind, label, duration (and channel where the format has
one). neo's event / epoch channels (Spike2, Blackrock .nev, Open Ephys, Neuralynx, Plexon …) and TDT epocs are
checked on stand-ins with known contents, MNE stim channels on a FIF written here. The last test reads the public
example files in testdata/ (NeuralEnsemble/ephy_testing_data, not in git); without that folder it checks nothing."""
import os
import tempfile

import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core.registry import find_reader
from nims.modlib.internal.io.neo_io import neo_event_count, neo_events
from nims.modules.reader.tdt_block import epoc_events

load_plugins()
TMP = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
TESTDATA = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "testdata")


class FakeRawIO:
    """What neo_events uses of a neo rawio: event channels with timestamps (ticks of 1/1000 s), durations, labels."""

    def __init__(self, channels):
        self.channels = channels  # [(name, id, timestamps, durations or None, labels)]
        self.header = {"event_channels": np.array([(n, i) for n, i, *_ in channels],
                                                  dtype=[("name", "U32"), ("id", "U8")])}

    def event_count(self, block_index, seg_index, event_channel_index):
        return len(self.channels[event_channel_index][2])

    def get_event_timestamps(self, block_index, seg_index, event_channel_index):
        _, _, ts, dur, lab = self.channels[event_channel_index]
        return np.asarray(ts), None if dur is None else np.asarray(dur), np.asarray(lab)

    def rescale_event_timestamp(self, ts, dtype, event_channel_index):
        return ts.astype(dtype) / 1000.0

    def rescale_epoch_duration(self, dur, dtype, event_channel_index):
        return dur.astype(dtype) / 1000.0


def test_neo_event_channels_give_kind_label_and_duration():
    r = FakeRawIO([("Keyboard", "30", [2000, 1000], None, ["99", "68"]),       # character codes
                   ("TextMark", "29", [1500], None, ["Odor on"]),
                   ("untitled", "11", [3000], None, [""]),                   # plain events: the name is the label
                   ("untitled", "12", [3500], None, [b"x"]),
                   ("Trials", "", [500], [250], ["go"])])                    # an epoch channel: with a duration
    ev = neo_events(r)
    assert neo_event_count(r) == 6
    assert list(ev.times) == [0.5, 1.0, 1.5, 2.0, 3.0, 3.5]
    assert ev.labels == ["go", "D", "Odor on", "c", "untitled (11)", "x"]
    assert ev.kinds == ["Trials", "Keyboard", "TextMark", "Keyboard", "untitled (11)", "untitled (12)"]
    assert list(ev.durations) == [0.25, 0, 0, 0, 0, 0] and ev.n_channel_events == 0


def test_neo_events_never_stop_the_signal():
    class Broken(FakeRawIO):
        def get_event_timestamps(self, *a, **k):
            raise OSError("damaged")
    assert neo_events(Broken([("TTL", "1", [1], None, [""])])).n_events == 0


class Epoc:
    def __init__(self, onset, offset, data):
        self.onset, self.offset, self.data = np.asarray(onset), np.asarray(offset), np.asarray(data)


class Block:
    def __init__(self, epocs):
        self.epocs = epocs


def test_tdt_epocs_give_store_value_and_duration():
    blk = Block({"PtC1": Epoc([1.0, 2.0], [1.5, np.inf], [16.0, 2064.0]), "Tick": Epoc([0.5], [0.5], [0.25])})
    ev = epoc_events(blk)
    assert list(ev.times) == [0.5, 1.0, 2.0] and ev.labels == ["0.25", "16", "2064"]
    assert ev.kinds == ["Tick", "PtC1", "PtC1"]
    assert list(ev.durations) == [0.0, 0.5, 0.0]  # no known offset: a point event


def test_mne_stim_channel_steps_become_events():
    import mne
    info = mne.create_info(["a", "STI 014"], 1000.0, ["eeg", "stim"])
    d = np.zeros((2, 3000))
    d[1, 500:510] = 5
    d[1, 1200:1201] = 3
    d[1, 1201:1300] = 7  # 3 then 7 straight after: two steps
    p = os.path.join(TMP.name, "stim_raw.fif")
    mne.io.RawArray(d, info, first_samp=2000, verbose="error").save(p, verbose="error")
    spec = find_reader(p)
    y = spec.func(p)
    assert y.t0 == 2.0 and np.allclose(y.events.times, [2.5, 3.2, 3.201])
    assert y.events.labels == ["5", "3", "7"] and y.events.kinds == ["STI 014"] * 3
    assert "events" not in spec.probe(p)["summary"]  # the probe reads no samples, stim channels included


def test_public_example_files():
    """Real files (testdata/, downloaded; see the module docstring): events, their kinds, and the probe's count."""
    if not os.path.isdir(TESTDATA):
        return
    expect = {  # file: (count, {kind: count} subset, some labels)
        "spike2/multi_sampling.smr": (8, {"TextMark": 1, "Keyboard": 3, "DigMark": 4}, {"Odor Mix 0.1Pa", "D"}),
        "spike2/File_spike2_1.smr": (5711, {"Keyboard": 9, "Stim": 6}, {"Stim"}),
        "blackrock/version_2_2/events/digital_input_trellis/digital_input_trellis.ns5":
            (643, {"digital_input_port": 643}, {"329"}),
        "tdt/epocs_with_payload/epocs_with_payload.tsq": (30, {"PAB_": 30}, {"16", "2064"}),
        "brainvision/File_brainvision_1.vhdr": (3, {"Stimulus": 1}, {"S 21"}),
        "edf/events/event_markers.bdf": (358, {}, set()),
        "neuralynx/cheetah/version_5_6_3/spikes/tetrode_ntt_unsorted/CSC1.ncs": (2, {}, {"Starting Recording"}),
    }
    for rel, (n, kinds, labels) in expect.items():
        path = os.path.join(TESTDATA, *rel.split("/"))
        if not os.path.exists(path):
            continue
        spec = find_reader(path)
        y = spec.func(path)
        y = next(iter(y.values())) if isinstance(y, dict) else y
        ev = y if y.kind == "events" else y.events
        assert ev.n_events == n, (rel, ev.n_events)
        counts = ev.kind_counts()
        assert all(counts.get(k) == c for k, c in kinds.items()), (rel, counts)
        assert labels <= set(ev.labels), (rel, labels - set(ev.labels))
        assert spec.probe(path)["summary"].get("events") == n, rel
    tdt = os.path.join(TESTDATA, "tdt", "dataset_1_single_block")
    if os.path.isdir(tdt):  # neo cannot parse this block: the probe comes from tdt's store list, as read
        p = os.path.join(tdt, "ECTest-220207-135355_ECTest_B1.tsq")
        spec = find_reader(p)
        y = spec.func(p)
        assert spec.probe(p)["summary"] == (y["out"] if isinstance(y, dict) else y).summary()


class FakeDigital:
    """A neo rawio with an Intan-style "USB board digital input channel" stream of 0/1 samples (1 kHz, t0 = 2 s)."""

    def __init__(self, lines):
        self.lines = np.asarray(lines, np.uint16).T  # samples x lines
        n_lines = self.lines.shape[1]
        self.header = {
            "signal_streams": np.array([("RHD2000 amplifier channel", "0"), ("USB board digital input channel", "4")],
                                       dtype=[("name", "U40"), ("id", "U4")]),
            "signal_channels": np.array([(f"DIN-{i:02d}", "4") for i in range(n_lines)],
                                        dtype=[("name", "U16"), ("stream_id", "U4")]),
        }

    def get_signal_size(self, block_index, seg_index, stream_index):
        return len(self.lines)

    def get_signal_sampling_rate(self, stream_index):
        return 1000.0

    def get_signal_t_start(self, block_index, seg_index, stream_index):
        return 2.0

    def get_analogsignal_chunk(self, block_index, seg_index, i_start, i_stop, stream_index):
        return self.lines[i_start:i_stop]


def test_intan_digital_input_lines_give_rising_edges():
    from nims.modlib.internal.io.neo_io import digital_edges
    from nims.modules.reader.neo_generic import _din_label
    line0 = [1, 1, 0, 0, 1, 1, 1, 0, 1, 0]  # high at the start: counts
    line1 = [0, 0, 0, 1, 1, 0, 0, 0, 0, 0]
    ev = digital_edges(FakeDigital([line0, line1]), "digital input", _din_label)
    assert np.allclose(ev.times, [2.0, 2.003, 2.004, 2.008]) and ev.labels == ["DIN1", "DIN2", "DIN1", "DIN1"]
    assert _din_label("camera") == "camera"  # a renamed line keeps its name
