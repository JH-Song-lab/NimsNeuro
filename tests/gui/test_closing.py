"""Closing the program while windows still compute: the computation is stopped, not waited for (Qt aborts the whole
program when a thread still runs while it is taken down)."""
import time
from dataclasses import dataclass

from PySide6.QtCore import QPointF

from helpers.qt import main_window, pump
from nims.framework.core import run_control
from nims.framework.core.params import param
from nims.framework.core.registry import processor
from nims.framework.datatype import TableData
from nims.framework.gui.main_window import window as window_module

STARTED: list[str] = []


@dataclass
class _SlowParams:
    name: str = param("a", label="Name")
    stoppable: bool = param(True, label="Stoppable")
    seconds: float = param(20.0, label="Seconds")


@processor("_Slow", inputs={}, outputs={"out": TableData}, params=_SlowParams, category="_test")
def _slow(p, **inputs):
    STARTED.append(p.name)
    end = time.time() + p.seconds
    while time.time() < end:
        time.sleep(0.02)
        if p.stoppable:
            run_control.check_cancel()
    return TableData.from_columns({"v": [1.0]})


def computing(w, *settings):
    """Table views on slow blocks, the first of them computing."""
    STARTED.clear()
    for k, s in enumerate(settings):       # the first starts at once, the others wait for it and are one batch
        src = w.add_processor("_Slow", QPointF(0, 200 * k))
        src.set_params(_SlowParams(**s))
        view = w.add_processor("Table view", QPointF(300, 200 * k))
        w.graph.connect(src, "out", view, "in")
        w.open_viewer(view)
    assert pump(lambda: STARTED, timeout=10)


def test_closing_stops_what_windows_compute():
    w = main_window()
    computing(w, {"name": "a", "seconds": 0.5}, {"name": "b"}, {"name": "c"})
    assert pump(lambda: "b" in STARTED, timeout=10)
    w.dirty = False
    start = time.time()
    assert w.close()
    assert time.time() - start < 5 and not w.live._worker.isRunning() and not w.still_computing
    pump(timeout=0.5)
    assert STARTED == ["a", "b"] and not w.live._worker.isRunning()     # what waited is not started any more


def test_closing_says_when_a_step_cannot_be_stopped():
    w, wait = main_window(), window_module.CLOSE_WAIT_MS
    computing(w, {"stoppable": False, "seconds": 3.0})
    w.dirty = False
    window_module.CLOSE_WAIT_MS = 200
    try:
        assert w.close() and w.still_computing      # nims/__main__.py ends the program without taking Qt down
    finally:
        window_module.CLOSE_WAIT_MS = wait
        assert w.live._worker.wait(10000)
