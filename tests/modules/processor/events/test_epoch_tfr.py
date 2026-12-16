"""Epoch time-frequency block: ERSP / ITC."""
import os
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import numpy as np
from PySide6.QtWidgets import QApplication

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.warnings import collect
from nims.framework.datatype import DataObject, EpochedData
from nims.framework.datatype.epoch_tfr import EpochTfrData

APP = QApplication.instance() or QApplication([])
load_plugins()
from nims.framework.gui.views import load_views  # noqa: E402

load_views()
FS = 1000.0


def run(name, inputs, **params):
    spec = PROCESSORS[name]
    return spec.run(spec.params_cls(**params), inputs)


def expect_error(fn, *fragments):
    try:
        fn()
    except ValueError as e:
        for f in fragments:
            assert f in str(e), (f, str(e))
        return
    raise AssertionError("ValueError expected")


# --- Epoch time-frequency -----------------------------------------------------------------------------
def burst_epochs(locked=False, n=30, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(1.5 * FS)) / FS - 0.5
    data = rng.normal(0, 1, (n, 2, len(t)))
    on = (t > 0.2) & (t < 0.5)
    for e in range(n):
        phase = 0.0 if locked else rng.uniform(0, 2 * np.pi)
        data[e, 0, on] += 5 * np.sin(2 * np.pi * 20 * t[on] + phase)  # 20 Hz burst, channel 1 only
    return EpochedData(data=data.astype(np.float32), fs=FS, channels=[1, 2], t_pre=0.5,
                       epoch_onsets=np.arange(n) * 2.0, epoch_labels=["x"] * n)


def test_epoch_tfr_ersp_itc():
    E = burst_epochs()
    r = run("Epoch time-frequency", {"in": E}, fmin=5, fmax=60, n_freqs=30)["out"]
    assert isinstance(r, EpochTfrData) and r.ersp.shape == (2, 30, 300) and r.unit == "%"
    fi, ti = np.unravel_index(np.argmax(r.ersp[0]), r.ersp[0].shape)
    assert 17 <= r.freqs[fi] <= 23 and 0.2 <= r.times[ti] <= 0.5, (r.freqs[fi], r.times[ti])
    assert r.ersp[0].max() > 1000 and r.ersp[0].max() > 5 * np.abs(r.ersp[1]).max()  # >10× the baseline power
    assert abs(np.median(r.ersp[0][:, r.times < -0.1])) < 50  # baseline ≈ 0 %
    # amplitude scale: a sine of amplitude 5 has power 25 (no baseline)
    p = run("Epoch time-frequency", {"in": E}, fmin=20, fmax=20, n_freqs=1, baseline="none", step_ms=0)["out"]
    assert p.ersp.shape == (2, 1, 1500) and np.isclose(p.ersp[0, 0, np.argmin(abs(p.times - 0.35))], 25, rtol=0.15)
    db = run("Epoch time-frequency", {"in": E}, fmin=20, fmax=20, n_freqs=1, baseline="dB")["out"]
    assert db.ersp[0, 0].max() > 20  # dB
    # ITC: random phase -> low, phase-locked burst -> close to 1
    assert r.itc[0][fi, ti] < 0.5
    L = run("Epoch time-frequency", {"in": burst_epochs(locked=True)}, fmin=20, fmax=20, n_freqs=1)["out"]
    assert L.itc[0, 0, np.argmin(abs(L.times - 0.35))] > 0.95 and L.itc[1, 0].mean() < 0.4
    with collect() as w:
        run("Epoch time-frequency", {"in": E}, fmin=1, fmax=10, n_freqs=3, cycles=7)
    assert any("longer than the epoch" in m for m in w.messages)
    post = EpochedData(data=E.data[:, :, 500:], fs=FS, channels=[1, 2], t_pre=0.0, epoch_labels=E.epoch_labels)
    expect_error(lambda: run("Epoch time-frequency", {"in": post}), "time before the onset")
    expect_error(lambda: run("Epoch time-frequency", {"in": E}, fmax=600), "below half the sampling rate")
    with tempfile.TemporaryDirectory() as tmp:
        f = os.path.join(tmp, "tfr.npz")
        r.save(f)
        back = DataObject.load(f)
        assert isinstance(back, EpochTfrData) and np.allclose(back.ersp, r.ersp) and back.baseline == r.baseline
