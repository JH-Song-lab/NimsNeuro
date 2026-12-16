"""Condition difference block."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import numpy as np
from PySide6.QtWidgets import QApplication

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.datatype import EpochedData, SignalData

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


def bump_epochs(n_ch=2, fs=FS):
    """6 epochs (-0.2 … 0.6 s): label "a" has a +5 Gaussian bump at 0.1 s, "b" a -3 bump at 0.3 s."""
    t = np.arange(int(0.8 * fs)) / fs - 0.2
    a = 5 * np.exp(-((t - 0.1) / 0.02) ** 2)
    b = -3 * np.exp(-((t - 0.3) / 0.03) ** 2)
    data = np.zeros((6, n_ch, len(t)))
    labels = ["a", "b", "a", "b", "a", "b"]
    for e, lab in enumerate(labels):
        data[e, :, :] = (a if lab == "a" else b) * (1 + 0.1 * e)  # epochs differ a little
        data[e, 1, :] *= 2  # channel 2 = twice channel 1
    return EpochedData(data=data.astype(np.float32), fs=fs, channels=[1, 2], t_pre=0.2,
                       epoch_onsets=np.arange(6) * 2.0 + 1.0, epoch_labels=labels, bad_channels=[])


def test_condition_difference():
    E = bump_epochs()
    d = run("Condition difference", {"in": E}, label_a="a", label_b="b")["out"]
    want = E.data[[0, 2, 4]].astype(np.float64).mean(axis=0) - E.data[[1, 3, 5]].astype(np.float64).mean(axis=0)
    assert isinstance(d, SignalData) and d.t0 == -0.2 and np.allclose(d.data, want, atol=1e-5)
    d = run("Condition difference", {"in": E}, label_a="a, b", label_b="b", method="median")["out"]
    assert d.n_samples == E.data.shape[2]
    expect_error(lambda: run("Condition difference", {"in": E}, label_a="a", label_b="zz"),
                 "'zz'", "condition B", '"a", "b"')
    expect_error(lambda: run("Condition difference", {"in": E}, label_a="", label_b="b"), "condition A")
