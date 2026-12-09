"""Spike Detection block (spike sorting step 1): compute, per-channel thresholds, live window (offscreen)."""
import os

import numpy as np

from nims.modlib.internal.spike.detect import SpikeDetectParams, detect_spikes
from nims.framework.core import load_plugins
from nims.framework.core.params import from_dict
from nims.framework.core.registry import PROCESSORS
from nims.framework.datatype import SpikeData
from nims.framework.datatype.annotations import annotate
from nims.framework.graph.model import DataNode, Graph, ProcessorNode

from helpers.spike import _pump, spiky_signal

load_plugins()


def run(x, sorting=None, **params):
    spec = PROCESSORS["Spike Detection"]
    if ("high" in params or "low" in params) and "method" not in params:
        params["method"] = "µV"
    p = from_dict(spec.params_cls, params)
    ins = {"in": x} if x is not None else {}
    if sorting is not None:
        ins["sorting"] = sorting
    return spec.run(p, ins)["spikes"]


def test_block_matches_detect_spikes_and_view_settings_do_not_matter():
    spec = PROCESSORS["Spike Detection"]
    assert spec.kind == "processor" and spec.window == "Spike Detection" and spec.category == "Spike" and spec.outputs == {"spikes": SpikeData}
    x = spiky_signal()
    s = run(x, mode="Both", high=40, low=-40)
    ref = detect_spikes(x, SpikeDetectParams(mode="Both", high=40, low=-40))
    np.testing.assert_array_equal(s.peak_index, ref.peak_index)
    np.testing.assert_array_equal(s.waveforms, ref.waveforms)
    assert s.history[-1]["op"] == "Spike Detection"
    # shown channels / current channel are view settings: same object back, no new work
    again = run(x, mode="Both", high=40, low=-40, view="selected", view_channels=["2"], channel="3")
    assert again is s
    # a channel with its own threshold
    own = run(x, mode="Both", high=40, low=-40, thresholds={"2": {"method": "µV", "mode": "Low", "high": 40,
                                                                  "low": -1000}})
    assert own.counts().get(2, 0) == 0 and own.counts()[1] == s.counts()[1]


def test_saved_spikes_are_shown_as_saved():
    x = spiky_signal()
    s = run(x, mode="Low", low=-40)
    shown = run(None, sorting=s)           # without the recording: the saved spikes as they are
    np.testing.assert_array_equal(shown.peak_index, s.peak_index)


def test_threshold_change_changes_detection():
    x = spiky_signal()
    assert run(x, mode="Low", low=-40).n_spikes > 0 and run(x, mode="Low", low=-1000).n_spikes == 0


def test_annotations_skip_bad_intervals_and_channels():
    x = spiky_signal()
    clean = run(x, mode="Low", low=-40)
    t_peaks = clean.peak_times[clean.spike_channel == 1]
    a, b = float(t_peaks[0]) - 0.001, float(t_peaks[2]) + 0.001
    y = annotate(x, intervals=[[a, b]], channels=[3])
    s = run(y, mode="Low", low=-40)
    assert 3 not in s.counts() and not np.any((s.peak_times >= a) & (s.peak_times < b))
    keep = ~((clean.peak_times >= a) & (clean.peak_times < b)) & (clean.spike_channel != 3)
    assert keep.sum() < clean.n_spikes - clean.counts()[3]   # the interval really removed spikes
    np.testing.assert_array_equal(s.peak_index, clean.peak_index[keep])
    assert s.bad_channels == [3] and s.bad_intervals == [[a, b]]
    np.testing.assert_array_equal(detect_spikes(y, SpikeDetectParams(mode="Low", low=-40)).peak_index, s.peak_index)


def _window():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from nims.framework.gui.main_window.window import MainWindow
    app = QApplication.instance() or QApplication([])
    mw = MainWindow()
    g: Graph = mw.graph
    d = g.add_node(DataNode())
    d.data = spiky_signal(n_ch=8, seconds=1.0)
    v = g.add_node(ProcessorNode("Spike Detection", {"method": "µV", "mode": "Low", "low": -40.0}))
    g.connect(d, "out", v, "in")
    w = mw.open_viewer(v)
    assert w is not None and type(w).__name__ == "SpikeDetectionWindow"
    assert _pump(app, lambda: w.spikes is not None), w._status.text()
    assert _pump(app, lambda: w.busy_bar.isHidden())       # the moving bar goes once the values are in
    return app, mw, v, w


def test_window_all_or_chosen_channels_and_per_channel_lines():
    app, mw, node, w = _window()
    try:
        first = w.spikes
        assert w.traces.shown == list(range(1, 9)) and len(w.traces.lines) == 8   # one Low line per channel
        ticks = w.traces.plot.getAxis("left")._tickLevels[0]
        assert ticks[0][1] == "1" and "Hz" not in ticks[0][1]                   # channel names only
        # drag channel 3's line: channel 3 gets its own threshold, the others keep theirs
        line = w.traces.lines[(3, "low")]
        line.setValue(line.offset - 1000.0)
        line.sigPositionChangeFinished.emit(line)
        assert not w.busy_bar.isHidden()                         # recomputing: the bar moves
        assert node.params.thresholds["3"]["low"] == -1000.0 and node.params.low == -40.0 and w.channel == 3
        assert _pump(app, lambda: w.spikes is not first and w.spikes.counts().get(3, 0) == 0)
        assert w.spikes.counts()[2] == first.counts()[2]
        # chosen channels: only 2 and 5, and the result object stays the same (view setting)
        result = w.spikes
        w._set_chosen(["2", "5"])
        assert w.traces.shown == [2, 5] and node.params.view == "selected" and w.spikes is result
        # nothing ticked: the current channel alone, large; ↑ / ↓ step channels
        w._set_chosen([])
        w.pick_channel(4)
        assert w.traces.shown == [4] and w.traces.single() and w.traces.nav.on_channel is not None
        w.traces.nav.on_channel(1)
        assert w.channel == 5 and w.traces.shown == [5]
        assert "Channel 5" in w.scope_info.text() and "spikes" in w.scope_info.text()
        # double-click: back to the view before; again on channel 6: that channel alone
        w._set_chosen(["2", "5"])
        w.traces.rowDoubleClicked.emit(5)
        assert w.traces.shown == [5] and w.traces.plot.getAxis("left").labelText == "µV"
        w.traces.rowDoubleClicked.emit(5)
        assert w.traces.shown == [2, 5]
        # back to all channels
        w.rb_all.setChecked(True)
        assert node.params.view == "all" and len(w.traces.shown) == 8
        # the panel edits the threshold for all channels (channel 5 has none of its own)
        w.panel.low.setValue(-35.0)
        assert node.params.low == -35.0 and "5" not in node.params.thresholds
    finally:
        w.close()
        mw.live.wait(5000)
        mw.dirty = False
        mw.close()


def test_default_threshold_is_mad_minus_4_5_sigma():
    from helpers.spike import noisy_channels
    spec = PROCESSORS["Spike Detection"]
    p = spec.params_cls()
    assert (p.method, p.mode, p.low_sd) == ("MAD", "Low", -4.5)
    s = spec.run(p, {"in": noisy_channels()})["spikes"]
    per = s.detection["per_channel"]
    assert all(abs(per[str(c)]["low_uv"] + 4.5 * per[str(c)]["sigma"]) < 1e-6 for c in (1, 2, 3))
    # every injected spike on every channel, whatever its noise level (at most a stray crossing on the loudest)
    assert s.counts()[1] == s.counts()[2] == 19 and 19 <= s.counts()[3] <= 21


def test_noise_sigma_leaves_out_bad_intervals():
    """σ (and so the MAD threshold) comes from the clean time only: a loud artifact in a bad interval does not raise
    it. Known answer: σ of the noise outside the interval."""
    from nims.framework.datatype import SignalData
    from nims.modlib.internal.spike.threshold import noise_sigma
    rng = np.random.default_rng(5)
    fs, n = 20000.0, 40000
    data = rng.normal(0, 5.0, size=(1, n))
    data[0, 10000:30000] = rng.normal(0, 200.0, size=20000)          # half the time: a huge artifact
    x = annotate(SignalData(data=data.astype(np.float32), fs=fs, channels=[1]), intervals=[[0.5, 1.5]])
    spec = PROCESSORS["Spike Detection"]
    per = spec.run(spec.params_cls(), {"in": x})["spikes"].detection["per_channel"]["1"]
    clean = np.r_[data[0, :10000], data[0, 30000:]].astype(np.float32)
    assert abs(per["sigma"] - noise_sigma(clean)) < 1e-6 * per["sigma"]
    assert 4.8 < per["sigma"] < 5.2 and abs(per["low_uv"] + 4.5 * per["sigma"]) < 1e-6
    whole = spec.run(spec.params_cls(), {"in": SignalData(data=data.astype(np.float32), fs=fs, channels=[1])})
    assert whole["spikes"].detection["per_channel"]["1"]["sigma"] > 2.5 * per["sigma"]   # ~15 with the artifact in


def _biphasic(fs=20000.0, seconds=2.0, seed=3):
    """Spikes with a trough and, 0.4 ms later, a peak; every 2nd one has the larger peak (Both mode marks it
    there). Returns (signal, trough samples)."""
    from nims.framework.datatype import SignalData
    rng = np.random.default_rng(seed)
    n = int(fs * seconds)
    data = rng.normal(0, 2, size=(1, n))
    t = np.arange(-20, 30)
    troughs = np.arange(1000, n - 1000, 1100)
    for k, at in enumerate(troughs):
        up = 90.0 if k % 2 else 40.0
        data[0, at + t] += -60 * np.exp(-0.5 * (t / 2.0) ** 2) + up * np.exp(-0.5 * ((t - 8) / 2.0) ** 2)
    return SignalData(data=data.astype(np.float32), fs=fs, channels=[1]), troughs


def test_align_puts_both_threshold_spikes_on_one_phase():
    from nims.modlib.internal.spike.detect import NEGATIVE, POSITIVE, align_peaks
    from helpers.spike import detect
    x, troughs = _biphasic()
    plain = detect(x, mode="Both", high=30, low=-30)
    assert plain.n_spikes == len(troughs)
    assert not np.array_equal(plain.peak_index, troughs)                  # half of them sit on the peak
    neg = detect(x, mode="Both", high=30, low=-30, align=NEGATIVE)
    assert len(neg.peak_index) == len(troughs) and np.abs(neg.peak_index - troughs).max() <= 1   # on the trough
    assert (np.argmin(neg.waveforms, axis=1) == neg.pre).all()
    assert neg.detection["align"] == NEGATIVE
    pos = detect(x, mode="Both", high=30, low=-30, align=POSITIVE)
    assert len(pos.peak_index) == len(troughs) and np.abs(pos.peak_index - troughs - 8).max() <= 1
    # two marks of one spike land on one sample: counted once; windows leaving the data are dropped
    assert align_peaks(x.data[0], np.array([troughs[0], troughs[0] + 8]), NEGATIVE, 20, 40, 40).tolist() == \
        [troughs[0]]
    assert align_peaks(x.data[0], np.array([5]), NEGATIVE, 3, 40, 40).tolist() == []


def test_detection_panel_align_setting():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from nims.modlib.internal.windows.spike_detection_panel import DetectionPanel
    from nims.modules.processor.spike.spike_detection import SpikeDetectionParams
    QApplication.instance() or QApplication([])
    panel = DetectionPanel()
    got = []
    panel.changed.connect(got.append)
    panel.load(SpikeDetectionParams())
    assert panel.align.currentText() == "Detected peak" and not panel.align_ms.isEnabled()
    panel.align.setCurrentText("Negative peak")
    assert got[-1] == {"align": "Negative peak"}
import os

import numpy as np
from scipy import signal

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.datatype import SignalData, SpikeData
from nims.framework.graph.model import ProcessorNode

from helpers.analysis import ANALYSES, run_analysis  # noqa: E402

load_plugins()
FS_SPIKY = 20000.0


def run_out(name, x, **params):
    if name in ANALYSES:  # former blocks, now algorithms used by the viewers
        return run_analysis(name, x, **params)
    spec = PROCESSORS[name]
    p = spec.params_cls(**params)
    return spec.run(p, {"in": x})["out"]


def spiky_signal(n_ch=4, seconds=2.0, seed=1):
    """Noise plus negative and positive spikes at known places."""
    rng = np.random.default_rng(seed)
    n = int(FS_SPIKY * seconds)
    data = rng.normal(0, 5, size=(n_ch, n))
    shape_a = -80 * np.exp(-0.5 * ((np.arange(40) - 20) / 3) ** 2)          # negative spike
    shape_b = 90 * np.exp(-0.5 * ((np.arange(40) - 20) / 6) ** 2)          # wider, other sign
    for ch in range(n_ch):
        for k, pos in enumerate(range(1000, n - 1000, 997)):
            data[ch, pos:pos + 40] += shape_a if k % 2 == 0 else shape_b * (-1 if ch % 2 else 1)
    return SignalData(data=data.astype(np.float32), fs=FS_SPIKY, channels=list(range(1, n_ch + 1)))


def test_spike_detect_block_waveforms():
    x = spiky_signal()
    s = run_out("Spike Detect", x, mode="Low", low=-40)
    assert isinstance(s, SpikeData) and s.n_spikes > 0
    assert s.waveforms.shape[1] == s.pre + s.post == 80
    # the snippet's sample at index `pre` is the detected peak
    for i in [0, s.n_spikes // 2, s.n_spikes - 1]:
        row = x.channels.index(int(s.spike_channel[i]))
        assert s.waveforms[i, s.pre] == x.data[row, s.peak_index[i]]
    assert set(s.counts()) == {1, 2, 3, 4}


# --- a long signal still in its file (large recordings) -----------------------------------------------------
def test_detection_on_a_signal_in_its_file_equals_the_whole_signal_in_memory():
    import dataclasses
    from nims.modlib.internal.spike import spike_compute
    from tests.helpers.in_file import in_file
    x = annotate(spiky_signal(n_ch=6, seconds=3.0), intervals=[[1.0, 1.2]], channels=[4])
    x = dataclasses.replace(x, data=np.asarray(x.data, np.float32))
    row = x.n_samples * 4
    usable = spike_compute.usable_memory
    # room for two channels at a time (+ the threads' work): three passes over the file
    spike_compute.usable_memory = lambda: (2 + 2 * spike_compute.WORK_ROWS) * row
    try:
        for params in [dict(), dict(mode="Both", align="Negative peak"), dict(method="µV", low=-40.0)]:
            whole = run(x, **params)
            with in_file(x) as y:
                groups = spike_compute.channel_groups(y, [c for c in y.channels if c not in y.bad_channels])
                assert [len(g) for g in groups] == [2, 2, 1]
                parts = run(y, **params)
            for name in ("spike_channel", "peak_index", "waveforms"):
                np.testing.assert_array_equal(getattr(parts, name), getattr(whole, name), err_msg=f"{params} {name}")
            assert parts.detection == whole.detection
    finally:
        spike_compute.usable_memory = usable
