"""Link time (nims/framework/gui/windows/time_link.py): windows with "Link time" ticked show the same time range."""
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF

from helpers.qt import add_sample, close_window, main_window, pump, set_sample
from nims.api.gui import TIME_EVENT, link_time_axis
from nims.framework.gui.windows.time_link import plot_time_range, show_time_range


def _x(w):
    return tuple(w.traces.plot.viewRange()[0])


def test_axis_mapping_known_answer():
    """time = offset + axis value * scale (an axis in ms that starts at the start of the data, t0 = 5 s)."""
    plot = pg.PlotWidget()
    link_time_axis(plot, TIME_EVENT, scale=0.001, offset=5.0)
    plot.setXRange(100.0, 300.0, padding=0)
    np.testing.assert_allclose(plot_time_range(plot.plotItem), (5.1, 5.3))
    show_time_range(plot.plotItem, 6.0, 6.5)
    np.testing.assert_allclose(plot.viewRange()[0], (1000.0, 1500.0))


def test_signal_views_follow_each_other_only_when_ticked():
    mw = main_window()
    try:
        src = add_sample(mw, "signal")
        wins = [mw.open_viewer(mw.add_processor("Signal view", QPointF(300, 200 * i), src)) for i in range(3)]
        epochs = mw.open_viewer(mw.add_processor("Epochs view", QPointF(600, 0),
                                                 mw.add_processor("Epochs", QPointF(300, 600), src)))
        a, b, c = wins
        assert pump(lambda: all(w.data is not None for w in wins) and epochs.widget is not None)
        assert all(w.time_box.isVisible() and not w.time_box.isChecked() for w in wins + [epochs])

        # nothing ticked: each window keeps its own range
        a.traces.plot.setXRange(0.2, 0.4, padding=0)
        assert _x(b) != _x(a)

        # ticking takes the range another ticked window shows (the first ticked one keeps its own)
        a.time_box.setChecked(True)
        assert np.allclose(_x(a), (0.2, 0.4))
        b.time_box.setChecked(True)
        np.testing.assert_allclose(_x(b), (0.2, 0.4))

        # zoom / pan / scroll in one moves the other; an unticked window and an epoch window stay
        before_c, before_ep = _x(c), tuple(epochs.widget.plot.viewRange()[0])
        epochs.time_box.setChecked(True)
        a.traces.plot.setXRange(0.5, 0.9, padding=0)
        np.testing.assert_allclose(_x(b), (0.5, 0.9))
        b.traces.scroll_h.setValue(b.traces.scroll_h.value() + 50)
        np.testing.assert_allclose(_x(a), _x(b))
        assert _x(c) == before_c
        np.testing.assert_allclose(epochs.widget.plot.viewRange()[0], before_ep)

        shared = _x(a)
        set_sample(src, seed=1)                    # new data (Live): linked windows stay on the shared range
        assert pump(lambda: a.data is not None and a.data.source["name"] == "sample1"
                    and b.data.source["name"] == "sample1")
        np.testing.assert_allclose(_x(a), shared)
        np.testing.assert_allclose(_x(b), shared)

        # unticked: no longer follows
        b.time_box.setChecked(False)
        a.traces.plot.setXRange(1.0, 1.2, padding=0)
        np.testing.assert_allclose(_x(b), shared)
    finally:
        close_window(mw)
