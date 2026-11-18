"""Shared helpers for the spike sorting tests (not a test module itself)."""
import os
import time

import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core.params import from_dict
from nims.framework.core.registry import PROCESSORS
from nims.framework.datatype import SignalData

load_plugins()
FS = 20000.0


def spiky_signal(n_ch=4, seconds=2.0, seed=1):
    """Noise plus negative and positive spikes at known places (as tests/test_processing.py)."""
    rng = np.random.default_rng(seed)
    n = int(FS * seconds)
    data = rng.normal(0, 5, size=(n_ch, n))
    shape_a = -80 * np.exp(-0.5 * ((np.arange(40) - 20) / 3) ** 2)
    shape_b = 90 * np.exp(-0.5 * ((np.arange(40) - 20) / 6) ** 2)
    for ch in range(n_ch):
        for k, pos in enumerate(range(1000, n - 1000, 997)):
            data[ch, pos:pos + 40] += shape_a if k % 2 == 0 else shape_b * (-1 if ch % 2 else 1)
    return SignalData(data=data.astype(np.float32), fs=FS, channels=list(range(1, n_ch + 1)))


def noisy_channels(sigmas=(5.0, 10.0, 20.0), seconds=2.0, seed=3):
    """Gaussian noise of a different level per channel, plus big negative spikes every 0.1 s."""
    rng = np.random.default_rng(seed)
    n = int(FS * seconds)
    data = np.stack([rng.normal(0, s, n) for s in sigmas])
    shape = -300 * np.exp(-0.5 * ((np.arange(40) - 20) / 3) ** 2)
    for ch in range(len(sigmas)):
        for pos in range(1000, n - 1000, 2000):
            data[ch, pos:pos + 40] += shape
    return SignalData(data=data.astype(np.float32), fs=FS, channels=list(range(1, len(sigmas) + 1)))


def detect(x=None, sorting=None, **params):
    """Spike Detection block output (spikes). Given µV values (high / low) without a unit mean µV."""
    if ("high" in params or "low" in params) and "method" not in params:
        params["method"] = "µV"
    spec = PROCESSORS["Spike Detection"]
    ins = {k: v for k, v in (("in", x), ("sorting", sorting)) if v is not None}
    return spec.run(from_dict(spec.params_cls, params), ins)["spikes"]


def cluster(s, **params):
    """Spike Clustering block output (clusters)."""
    spec = PROCESSORS["Spike Clustering"]
    return spec.run(from_dict(spec.params_cls, params), {"spikes": s})["clusters"]


def pump(app, cond, timeout=20.0):
    """Run the Qt event loop until cond() is true (or the timeout)."""
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    app.processEvents()
    return cond()


_pump = pump


def main_window():
    """(app, MainWindow) offscreen."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from nims.framework.gui.main_window.window import MainWindow
    app = QApplication.instance() or QApplication([])
    return app, MainWindow()


def close(w, mw):
    w.close()
    mw.live.wait(5000)
    mw.dirty = False
    mw.close()
