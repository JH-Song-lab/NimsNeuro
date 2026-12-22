"""Offscreen Qt for GUI tests: the application, waiting for the live worker, a main window, and a hidden
"_Sample" block that puts any sample data type on the canvas.

    from helpers.qt import APP, pump, main_window, close_window, add_sample
    w = main_window()
    src = add_sample(w, "spikes")                 # a block giving sample spikes
    view = w.add_processor("Spike waveform view", QPointF(300, 0), src)
    set_sample(src, seed=1)                       # change what it gives: windows below follow (Live)
    close_window(w)
"""
from __future__ import annotations

import atexit
import os
import time
from dataclasses import dataclass, replace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import numpy as np  # noqa: E402
from PySide6.QtCore import QPointF  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from helpers.samples import sample, sample_types  # noqa: E402
from nims.framework.core import load_plugins  # noqa: E402
from nims.framework.core.params import param  # noqa: E402
from nims.framework.core.registry import processor  # noqa: E402
from nims.framework.datatype import SignalData  # noqa: E402
from nims.framework.graph import model as M  # noqa: E402

APP = QApplication.instance() or QApplication([])
# Qt without a screen ("offscreen") crashes at exit when the clipboard still holds something (plain Qt does too)
atexit.register(lambda: APP.clipboard().clear())
load_plugins()

from nims.framework.gui.main_window import MainWindow  # noqa: E402  (needs the QApplication)
from nims.framework.gui.views import load_views  # noqa: E402

load_views()
SAMPLE_TYPES = sample_types()


@dataclass
class _SampleParams:
    kind: str = param("signal", label="Kind", choices=list(SAMPLE_TYPES))
    seed: int = param(0, label="Seed", min=0)


@processor("_Sample", inputs={}, params=_SampleParams, category="_test",
           outputs_fn=lambda p: {"out": SAMPLE_TYPES[p.kind]})
def _sample_block(p, **inputs):
    """Test-only source of sample data (hidden from the palette: its category starts with "_")."""
    return sample(p.kind, p.seed)


def pump(cond=lambda: False, timeout: float = 8.0) -> bool:
    """Process Qt events until cond() is true or the time is up (values come from a worker thread)."""
    end = time.time() + timeout
    while time.time() < end:
        APP.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    APP.processEvents()
    return bool(cond())


def main_window() -> MainWindow:
    w = MainWindow()
    w.resize(1400, 860)
    w.show()
    return w


def signal_file(folder: str, n_ch: int = 4, n: int = 4000, seed: int = 0, fs: float = 1000.0) -> str:
    """A small noise recording saved as .npz (a file to load into a data block)."""
    p = os.path.join(folder, f"raw{seed}.npz")
    rng = np.random.default_rng(seed)
    SignalData(data=rng.normal(size=(n_ch, n)).astype(np.float32), fs=fs, channels=list(range(1, n_ch + 1))).save(p)
    return p


def window_with_files(folder: str, n_files: int = 1):
    """A main window with `n_files` data blocks (small recordings in `folder`); returns (window, data blocks)."""
    w = main_window()
    for i in range(n_files):
        w.add_data_files([signal_file(folder, seed=i)], QPointF(0, 200 * i))
    return w, [n for n in w.graph.nodes.values() if isinstance(n, M.DataNode)]


def close_window(w: MainWindow):
    if w.busy:
        w.stop_run()
        pump(lambda: not w.busy, 30)
    for sw in w.view_windows() + list(getattr(w, "_viewer_windows", {}).values()):
        try:
            sw.close()
        except RuntimeError:
            pass
    w.dirty = False
    w.live.wait(5000)
    w.close()
    pump(timeout=0.05)


def add_sample(w: MainWindow, kind: str, pos: QPointF | None = None, seed: int = 0):
    node = w.add_processor("_Sample", pos or QPointF(0, 0))
    node.set_params(replace(node.params, kind=kind, seed=seed))
    return node


def set_sample(node, **changes):
    node.set_params(replace(node.params, **changes))
