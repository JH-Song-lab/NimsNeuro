"""Signal view of a recording still in its file: what the read-ahead hands the curves is the file's samples
(zoomed in) or their exact min/max (zoomed out), also after scrolling reused the old buffer and read only the
new part; the overview is the exact min/max of its bins."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402

from helpers.in_file import in_file  # noqa: E402
from helpers.qt import pump  # noqa: E402
from nims.framework.datatype import SignalData  # noqa: E402
from nims.modlib.internal.widgets import file_traces  # noqa: E402
from nims.modlib.internal.widgets.file_traces import FileTraceFeeder, minmax  # noqa: E402

FS = 1000.0


def signal(n_ch=3, n=200_000):
    rng = np.random.default_rng(0)
    return SignalData(data=rng.normal(size=(n_ch, n)).astype(np.float32), fs=FS, channels=[1, 2, 3], t0=5.0)


def drawn(feeder, got, t_a, t_b, pixels=500):
    """Ask for a view and wait for the exact buffer for it; returns its (t, y)."""
    feeder.view_changed(t_a, t_b, pixels)
    a, b = int((t_a - 5.0) * FS), int((t_b - 5.0) * FS)
    unit = feeder._detail(b - a, pixels)
    buf = lambda: feeder.buffer   # noqa: E731
    assert pump(lambda: buf() is not None and buf().unit == unit and buf().a <= a and b <= buf().b, timeout=10)
    pump(timeout=0.05)            # its points delivered on the GUI thread
    return got[-1]


def test_points_are_the_file_samples_after_scrolling_and_zooming():
    x = signal()
    pieces = file_traces.PIECE_BYTES
    file_traces.PIECE_BYTES = 3 * 4 * 1000      # small pieces: many reads, reuse of the old buffer
    try:
        with in_file(x) as y:
            got = []
            f = FileTraceFeeder(y, lambda t, v: got.append((t, v)))
            try:
                for t_a in (10.0, 10.7, 11.5, 13.0, 12.2):           # zoomed in: the samples themselves
                    t, v = drawn(f, got, t_a, t_a + 1.0)
                    assert f.buffer.unit == 1
                    i = np.round((t - 5.0) * FS).astype(int)
                    np.testing.assert_array_equal(v, x.data[:, i])
                t, v = drawn(f, got, 20.0, 120.0)                    # zoomed out: min/max of each bin
                unit = f.buffer.unit
                assert unit > 1
                lo, hi = minmax(x.data[:, f.buffer.a:f.buffer.b], unit)
                k = slice(0, lo.shape[1])
                np.testing.assert_array_equal(f.buffer.parts[0][:, k], lo)
                np.testing.assert_array_equal(f.buffer.parts[1][:, k], hi)
                pump(lambda: f.progress() >= 1, timeout=20)          # overview: exact min/max of its bins
                lo, hi = minmax(x.data, f.ov_bin)
                np.testing.assert_array_equal(f.ov_lo, lo)
                np.testing.assert_array_equal(f.ov_hi, hi)
            finally:
                f.stop()
    finally:
        file_traces.PIECE_BYTES = pieces
