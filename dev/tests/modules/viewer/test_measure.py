"""Measure tool (Signal view, Spike Detection, Artifact rejection): a picked point is a real sample, two points give
their difference."""
import os

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

FS = 1000.0


def _traces(data):
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from nims.framework.datatype import SignalData
    from nims.modlib.internal.windows.signal_viewer_traces import StackedTraces
    x = SignalData(data=np.asarray(data, np.float32), fs=FS, channels=[11, 12, 13], t0=2.0)
    w = StackedTraces()
    w.resize(1200, 700)
    w.show()
    w.set_data(x)
    w.set_spacing(1000.0)
    app.processEvents()
    return w, x, app


def _signal():
    data = np.zeros((3, 20_000))
    data[1] = np.linspace(-50, 50, 20_000)
    data[2, 12_345] = -400.0              # a one-sample spike on the third channel
    return data


def test_point_is_the_sample_of_the_trace_under_the_mouse():
    w, x, _ = _traces(_signal())
    w.plot.setXRange(2.0, 22.0, padding=0)        # zoomed out: 20 samples per pixel or so
    tool = w.measure
    # middle trace (zero line at -1000): a sample's own time and drawn height give that sample
    k = 7_000
    p = tool.locate(x.t0 + k / FS, -1000.0 + float(x.data[1, k]))
    assert p.channel == 12 and abs(p.index - k) <= 1
    # clicking near the tip of the spike (a few pixels off in time) gives the spike's peak sample
    t_spike = x.t0 + 12_345 / FS
    p = tool.locate(t_spike + 0.02, -2000.0 - 400.0)
    assert p.channel == 13 and p.index == 12_345
    assert tool.value(p) == (t_spike, -400.0)
    w.close()


def test_two_points_give_their_difference_and_a_third_starts_again():
    w, x, _ = _traces(_signal())
    tool = w.measure
    a, b, c = (tool.locate(x.t0 + k / FS, -1000.0 + float(x.data[1, k])) for k in (2_000, 2_400, 9_000))
    tool.pin(a)
    tool.pin(b)
    assert tool.points == [a, b]
    (ta, va), (tb, vb) = tool.value(a), tool.value(b)
    assert abs((tb - ta) - 0.4) < 2 / FS     # under a second: shown in ms
    (row_a, _), (row_b, _), (delta, _) = tool.rows()
    assert row_a == ["A   ch 12", f"{ta:.5f} s", f"{va:.2f} µV"] and row_b[1:] == [f"{tb:.5f} s", f"{vb:.2f} µV"]
    assert delta == ["Δ", f"{(tb - ta) * 1e3:+.3f} ms", f"{vb - va:+.2f} µV"]
    tool.pin(c)
    assert tool.points == [c]
    tool.clear()
    assert tool.points == []
    w.close()


def test_points_follow_new_data_and_drop_when_their_channel_is_gone():
    w, x, _ = _traces(_signal())
    tool = w.measure
    p = tool.locate(x.t0 + 3.0, -1000.0 + float(x.data[1, 3000]))
    tool.pin(p)
    from nims.framework.datatype import SignalData
    w.set_data(SignalData(data=x.data * 2, fs=FS, channels=[11, 12, 13], t0=2.0))
    assert tool.points == [p] and tool.value(p)[1] == 2 * float(x.data[1, p.index])
    w.set_data(SignalData(data=x.data[[0, 2]], fs=FS, channels=[11, 13], t0=2.0))
    assert tool.points == []
    w.close()
