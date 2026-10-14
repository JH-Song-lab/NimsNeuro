"""Wheel / keyboard paging of time plots (nims/gui/widgets/time_nav.py), offscreen Qt."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QKeyEvent, QWheelEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402


def _app():
    return QApplication.instance() or QApplication([])


def _wheel(plot, dy=0, dx=0, mods=Qt.NoModifier):
    vp = plot.viewport()
    pos = QPointF(vp.width() / 2, vp.height() / 2)
    e = QWheelEvent(pos, QPointF(vp.mapToGlobal(pos.toPoint())), QPoint(0, 0), QPoint(dx, dy),
                    Qt.NoButton, mods, Qt.NoScrollPhase, False)
    QApplication.sendEvent(vp, e)


def _key(widget, key, mods=Qt.NoModifier):
    QApplication.sendEvent(widget, QKeyEvent(QKeyEvent.KeyPress, key, mods))


def _plot(t1=100.0):
    import pyqtgraph as pg
    from nims.gui.widgets.time_nav import TimeNav
    plot = pg.PlotWidget()
    plot.resize(600, 300)
    t = np.linspace(0, t1, 10001)
    plot.plot(t, np.sin(t))
    plot.setLimits(xMin=0, xMax=t1)
    plot.setXRange(10, 20, padding=0)
    plot.setYRange(-1, 1, padding=0)
    return plot, TimeNav(plot)


def _x(plot):
    return plot.plotItem.getViewBox().viewRange()[0]


def test_wheel_moves_time_and_ctrl_wheel_zooms():
    app = _app()
    plot, nav = _plot()
    _wheel(plot, dy=-120)                      # one notch down → later by a tenth of the span
    a, b = _x(plot)
    assert abs(a - 11) < 1e-6 and abs(b - 21) < 1e-6
    _wheel(plot, dy=240)                       # two notches up → earlier
    a, b = _x(plot)
    assert abs(a - 9) < 1e-6 and abs(b - 19) < 1e-6
    _wheel(plot, dy=120, mods=Qt.ControlModifier)   # zoom in around the mouse (centre)
    a, b = _x(plot)
    assert abs((b - a) - 8) < 1e-6 and abs((a + b) / 2 - 14) < 0.2
    _wheel(plot, dy=-120 * 30, mods=Qt.ControlModifier)   # zoom far out: clamped to the recording
    a, b = _x(plot)
    assert a >= 0 and b <= 100 + 1e-9
    app.processEvents()


def test_keys_page_and_stop_at_the_ends():
    _app()
    plot, nav = _plot()
    _key(plot, Qt.Key_Right)
    assert abs(_x(plot)[0] - 12.5) < 1e-6
    _key(plot, Qt.Key_Right, Qt.ShiftModifier)
    assert abs(_x(plot)[0] - 22.5) < 1e-6
    _key(plot, Qt.Key_PageUp)
    assert abs(_x(plot)[0] - 12.5) < 1e-6
    _key(plot, Qt.Key_End)
    a, b = _x(plot)
    assert abs(b - 100) < 1e-6 and abs((b - a) - 10) < 1e-6
    _key(plot, Qt.Key_PageDown)                # already at the end: stays
    assert abs(_x(plot)[1] - 100) < 1e-6
    _key(plot, Qt.Key_Home)
    assert abs(_x(plot)[0]) < 1e-6


def test_up_down_go_to_channels_and_shift_wheel():
    _app()
    plot, nav = _plot()
    steps = []
    nav.on_channel = steps.append
    _key(plot, Qt.Key_Down)
    _key(plot, Qt.Key_Up)
    assert steps == [1, -1]
    # one channel without a y step: Shift+wheel zooms the amplitude
    lo, hi = plot.plotItem.getViewBox().viewRange()[1]
    _wheel(plot, dy=120, mods=Qt.ShiftModifier)
    lo2, hi2 = plot.plotItem.getViewBox().viewRange()[1]
    assert (hi2 - lo2) < (hi - lo)
    # stacked channels: Shift+wheel / ↑↓ move the view by the spacing
    nav.on_channel = None
    nav.y_step = lambda: 0.5
    lo, hi = plot.plotItem.getViewBox().viewRange()[1]
    _key(plot, Qt.Key_Down)
    lo2, _ = plot.plotItem.getViewBox().viewRange()[1]
    assert abs((lo - lo2) - 0.5) < 1e-6
    _wheel(plot, dy=120, mods=Qt.ShiftModifier)
    lo3, _ = plot.plotItem.getViewBox().viewRange()[1]
    assert abs(lo3 - lo) < 1e-6


def test_signal_viewer_stacked_traces():
    _app()
    from nims.data import SignalData
    from nims.gui.viewers.signal_viewer_traces import StackedTraces
    x = SignalData(data=np.random.default_rng(0).normal(size=(4, 20000)), fs=1000.0, channels=[1, 2, 3, 4])
    w = StackedTraces()
    w.resize(800, 400)
    w.set_data(x)
    a, b = w.plot.viewRange()[0]
    _wheel(w.plot, dy=-120)
    a2, b2 = w.plot.viewRange()[0]
    assert a2 > a and abs((b2 - a2) - (b - a)) < 1e-6
    assert w.scroll_h.value() == int(a2 * w.SCALE)   # the scrollbar follows
    ylo, _ = w.plot.viewRange()[1]
    _key(w.plot, Qt.Key_Down)
    assert abs((ylo - w.plot.viewRange()[1][0]) - w.spacing) < 1e-6


def test_signal_viewer_double_click_shows_one_channel():
    _app()
    from PySide6.QtCore import QPointF
    from nims.data import SignalData
    from nims.gui.viewers.signal_viewer_traces import StackedTraces
    x = SignalData(data=np.random.default_rng(2).normal(size=(4, 20000)), fs=1000.0, channels=[1, 2, 3, 4])
    w = StackedTraces()
    w.resize(800, 400)
    w.set_data(x)
    stacked_y = w.plot.viewRange()[1]
    rows = []
    w.channelClicked.connect(rows.append)

    class Click:   # a double-click at the height of row 2
        def double(self):
            return True

        def scenePos(self):
            return w.plot.plotItem.getViewBox().mapViewToScene(QPointF(1.0, -2 * w.spacing))
    w._scene_clicked(Click())
    assert w.single_row == 2 and rows == [2]
    assert w.curves[2].isVisible() and not w.curves[0].isVisible()
    assert len(w.curves[0].getOriginalDataset()[1]) == 20000      # hidden curves keep their data (fast way back)
    assert "µV" in w.plot.getAxis("left").labelText and w.nav.y_step is None
    w.nav.on_channel(1)                                   # ↓: next channel
    assert w.single_row == 3 and rows[-1] == 3
    w._scene_clicked(Click())                             # double-click again: all channels
    assert w.single_row is None and all(c.isVisible() for c in w.curves)
    np.testing.assert_allclose(w.plot.viewRange()[1], stacked_y, atol=1e-6)
    assert w.plot.getAxis("left").labelText == "" and w.nav.y_step is not None


def test_stack_scale_lines_stay_inside_each_row():
    from nims.gui.widgets.stack_scale import scale_step
    for spacing, step in ((50, 10), (100, 20), (400, 50), (500, 100), (1000, 200), (5000, 1000)):
        assert scale_step(spacing) == step and 2 * step <= 0.45 * spacing
