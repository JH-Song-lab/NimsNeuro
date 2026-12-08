"""Smooth: widths in ms (the same in time at any sampling rate), each setting shown only for its methods."""
import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core import params as P
from nims.framework.core.params import from_dict
from nims.framework.core.registry import PROCESSORS
from nims.framework.datatype import SignalData

load_plugins()
SPEC = PROCESSORS["Smooth"]


def run(x, **params):
    return SPEC.run(from_dict(SPEC.params_cls, params), {"in": x})["out"]


def step(fs, n_ms=200):
    """A step at the middle of n_ms ms."""
    n = int(n_ms * fs / 1000)
    d = np.zeros((1, n), np.float32)
    d[0, n // 2:] = 1.0
    return SignalData(data=d, fs=fs, channels=[1])


def rise_ms(y, fs):
    """Time from 10 % to 90 % of the step."""
    v = np.asarray(y.data[0], float)
    return (np.argmax(v >= 0.9) - np.argmax(v >= 0.1)) / fs * 1000.0


def test_widths_are_in_time_not_samples():
    for method, params in (("Gaussian", {"sigma_ms": 4.0}), ("Savitzky-Golay", {"window_ms": 11.0, "order": 1})):
        rises = [rise_ms(run(step(fs), method=method, **params), fs) for fs in (1000.0, 4000.0)]
        assert abs(rises[0] - rises[1]) <= 1.0, (method, rises)            # within a sample at 1 kHz
    y = run(step(1000.0), method="Median", window_ms=5.0)
    assert y.history[-1]["window_samples"] == 5
    assert run(step(4000.0), method="Median", window_ms=5.0).history[-1]["window_samples"] == 21   # 20 -> odd
    assert run(step(1000.0), method="Gaussian", sigma_ms=2.0).history[-1]["sigma_samples"] == 2.0


def test_each_setting_shows_for_its_methods():
    fields = {f.name: f for f in P.describe(SPEC.params_cls)}
    seen = {m: {n for n, f in fields.items() if f.shown(from_dict(SPEC.params_cls, {"method": m}))}
            for m in ("Median", "Gaussian", "Savitzky-Golay")}
    assert seen == {"Median": {"method", "window_ms"}, "Gaussian": {"method", "sigma_ms"},
                    "Savitzky-Golay": {"method", "window_ms", "order"}}
