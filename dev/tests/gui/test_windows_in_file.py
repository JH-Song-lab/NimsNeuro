"""Windows on a recording still in its file (FileArray): Signal view, Spike Detection, Artifact rejection, Time
editor and Measure get it as it is (not read whole first) and draw what is around the view. Moving inside what
was read ahead reads nothing, the curves are never emptied while new points come, and after a jump the view's
own part arrives first. Two windows on one recording share one overview."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402

from helpers.in_file import in_file  # noqa: E402
from helpers.qt import close_window, main_window, pump  # noqa: E402
from nims.framework.datatype import SignalData  # noqa: E402
from nims.framework.datatype.lazy import FileArray  # noqa: E402
from nims.framework.graph import model as M  # noqa: E402

FS = 1000.0
N = 400_000          # 400 s, 4 channels


def recording():
    rng = np.random.default_rng(2)
    d = rng.normal(0, 10, size=(4, N))
    d[:, ::5000] -= 120.0                       # a few spikes for Spike Detection
    return SignalData(data=d.astype(np.float32), fs=FS, channels=[1, 2, 3, 4])


# (block, params, input port, the window's TraceFeed, the curves it feeds)
WINDOWS = [
    ("Signal view", {}, "in", lambda w: w.traces.feed, lambda w: w.traces.curves[:4]),
    ("Spike Detection", {"method": "µV", "mode": "Low", "low": -60.0}, "in", lambda w: w.traces.feed,
     lambda w: w.traces.curves),
    ("Artifact rejection", {}, "in", lambda w: w.feed, lambda w: w._curves),
    ("Time editor", {}, "in", lambda w: w.feed, lambda w: [w.curve]),
    ("Measure", {}, "signal", lambda w: w.feed, lambda w: [w.curve]),
]


def _open(mw, block, params, port, y):
    g = mw.graph
    d = g.add_node(M.DataNode())
    d.data = y
    v = g.add_node(M.ProcessorNode(block, dict(params)))
    g.connect(d, "out", v, port)
    return mw.open_viewer(v)


def _points(curve):
    t, y = curve.getData()
    return (np.zeros(0), np.zeros(0)) if t is None else (np.asarray(t), np.asarray(y))


def test_each_window_draws_a_recording_in_its_file_around_the_view():
    x = recording()
    with in_file(x, piece_bytes=1 << 20) as y:
        for block, params, port, feed_of, curves_of in WINDOWS:
            mw = main_window()
            try:
                w = _open(mw, block, params, port, y)
                assert pump(lambda: feed_of(w).x is not None and feed_of(w).feeder is not None, 15), block
                feed = feed_of(w)
                assert isinstance(feed.x.data, FileArray), block            # got it as it is, not read whole
                shown = lambda: [c for c in curves_of(w) if c.isVisible()]   # noqa: E731
                assert pump(lambda: shown() and all(len(_points(c)[0]) for c in shown()), 15), block
                lo_all, hi_all = float(x.data.min()), float(x.data.max())
                for c in shown():
                    t, v = _points(c)
                    v = v[np.isfinite(v)]
                    if block != "Time editor":                 # (that one is squeezed into 0..1)
                        assert len(v) and lo_all <= v.min() and v.max() <= hi_all, block
            finally:
                close_window(mw)


def test_moving_reads_ahead_never_empties_the_curves_and_a_jump_draws_the_view_first():
    x = recording()
    with in_file(x, piece_bytes=1 << 20) as y:
        mw = main_window()
        try:
            w = _open(mw, "Spike Detection", {"method": "µV", "mode": "Low", "low": -60.0}, "in", y)
            assert pump(lambda: w.traces.feed.feeder is not None, 15)
            feed, plot = w.traces.feed, w.traces.plot
            f = feed.feeder
            plot.setXRange(100.0, 101.0, padding=0)            # zoomed in: samples themselves
            assert pump(lambda: f.buffer is not None and f.buffer.unit == 1 and f.buffer.a <= 100_000
                        and f.buffer.b >= 101_000, 15)
            sizes = []
            c = w.traces.curves[0]
            real = c.setData

            def watch(*a, **k):
                real(*a, **k)
                sizes.append(len(_points(c)[0]))
            c.setData = watch
            held = f.buffer
            plot.setXRange(100.3, 101.3, padding=0)            # inside what was read ahead: nothing read
            pump(timeout=0.3)
            assert f._request is None and f.buffer is held
            t, v = _points(c)
            np.testing.assert_array_equal(v[(t >= 100.3) & (t <= 101.3)],
                                          x.data[0, 100_300:101_301])                 # the file's samples
            got = []
            f._delivered.connect(lambda buf: got.append((buf.a, buf.b)))
            plot.setXRange(300.0, 301.0, padding=0)            # a jump: the view's part comes first
            assert pump(lambda: len(got) >= 2, 15)
            assert got[0][0] >= 299_999 and got[0][1] <= 301_002          # the view alone …
            assert got[1][0] < got[0][0] and got[1][1] > got[0][1]        # … then around it
            assert sizes and min(sizes) > 0                     # never emptied while waiting
            t, v = _points(c)
            np.testing.assert_array_equal(v[(t >= 300.0) & (t <= 301.0)], x.data[0, 300_000:301_001])
        finally:
            close_window(mw)


def test_two_windows_on_one_recording_share_its_overview():
    x = recording()
    with in_file(x, piece_bytes=1 << 20) as y:
        mw = main_window()
        try:
            a = _open(mw, "Signal view", {}, "in", y)
            g = mw.graph
            d = next(n for n in g.nodes.values() if isinstance(n, M.DataNode))
            v = g.add_node(M.ProcessorNode("Artifact rejection", {}))
            g.connect(d, "out", v, "in")
            b = mw.open_viewer(v)
            assert pump(lambda: a.traces.feed.feeder is not None and b.feed.feeder is not None, 15)
            assert a.traces.feed.feeder.ov is b.feed.feeder.ov
        finally:
            close_window(mw)


def test_measure_preview_on_a_signal_in_its_file_is_the_one_in_memory():
    """Values, errors (window outside the data, end before start) and the clipping warning (with the recording's
    span) are the same whether the signal is in memory or still in its file."""
    x = recording()
    with in_file(x, piece_bytes=1 << 20) as y:
        mw = main_window()
        try:
            wm, wf = _open(mw, "Measure", {}, "signal", x), _open(mw, "Measure", {}, "signal", y)
            assert pump(lambda: wm.input is not None and wf.input is not None and wf._file_row is not None, 15)
            for start, end in ((10.0, 10.5), (-0.5, 0.5), (399.5, 405.0), (500.0, 510.0), (2.0, 1.0), (-0.5, 0.0),
                               (399.999, 405.0)):   # (the last two touch an end of the data only)
                got = []
                for w in (wm, wf):
                    try:
                        got.append(w.preview_values(start, end))
                    except ValueError as e:
                        got.append(str(e))
                    w._update_preview(start, end)
                    got.append(w.preview.text())
                assert got[0] == got[2] and got[1] == got[3], (start, end, got)
        finally:
            close_window(mw)
