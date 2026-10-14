"""Spike Detection block (spike sorting step 1): compute, per-channel thresholds, live window (offscreen)."""
import os

import numpy as np

from nims.core import load_plugins
from nims.core.params import from_dict
from nims.core.registry import PROCESSORS
from nims.data import SpikeData
from nims.graph.model import DataNode, Graph, ProcessorNode

from test_spike_viewer import _pump, spiky_signal

load_plugins()


def run(x, sorting=None, **params):
    spec = PROCESSORS["Spike Detection"]
    p = from_dict(spec.params_cls, params)
    ins = {"in": x} if x is not None else {}
    if sorting is not None:
        ins["sorting"] = sorting
    return spec.run(p, ins)["spikes"]


def test_block_matches_the_spike_viewer_and_view_settings_do_not_matter():
    spec = PROCESSORS["Spike Detection"]
    assert spec.kind == "viewer" and spec.category == "Spike" and spec.outputs == {"spikes": SpikeData}
    x = spiky_signal()
    s = run(x, mode="Both", high=40, low=-40)
    ref = PROCESSORS["Spike Viewer"].run(from_dict(PROCESSORS["Spike Viewer"].params_cls,
                                                   {"mode": "Both", "high": 40, "low": -40}), {"in": x})["spikes"]
    np.testing.assert_array_equal(s.peak_index, ref.peak_index)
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


def _window():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from nims.gui.main_window.window import MainWindow
    app = QApplication.instance() or QApplication([])
    mw = MainWindow()
    g: Graph = mw.graph
    d = g.add_node(DataNode())
    d.data = spiky_signal(n_ch=8, seconds=1.0)
    v = g.add_node(ProcessorNode("Spike Detection", {"mode": "Low", "low": -40.0}))
    g.connect(d, "out", v, "in")
    w = mw.open_viewer(v)
    assert w is not None and type(w).__name__ == "SpikeDetectionWindow"
    assert _pump(app, lambda: w.spikes is not None), w._status.text()
    return app, mw, v, w


def test_window_all_or_chosen_channels_and_per_channel_lines():
    app, mw, node, w = _window()
    try:
        first = w.spikes
        assert w.traces.shown == list(range(1, 9)) and len(w.traces.lines) == 8   # one Low line per channel
        ticks = w.traces.plot.getAxis("left")._tickLevels[0]
        assert "Hz" in ticks[0][1]                                              # counts + rate per row
        # drag channel 3's line: channel 3 gets its own threshold, the others keep theirs
        line = w.traces.lines[(3, "low")]
        line.setValue(line.offset - 1000.0)
        line.sigPositionChangeFinished.emit(line)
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
