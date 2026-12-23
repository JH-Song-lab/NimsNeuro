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


def test_wide_gaussian_is_the_same_sum_without_hanging():
    """A wide sigma goes through a DCT: the same numbers as the direct sum, NaN reach included; a sigma far over the
    length is the channel's mean (it used to build an 8-sigma kernel: hang / MemoryError)."""
    from scipy.ndimage import gaussian_filter1d
    from nims.modules.processor.filter.smooth import _gaussian_dct
    rng = np.random.default_rng(0)
    d = rng.standard_normal(20000).cumsum()
    for sigma in (600.0, 3000.0, 30000.0):                       # radius 2400 .. > length
        assert np.allclose(_gaussian_dct(d, sigma), gaussian_filter1d(d, sigma), rtol=0, atol=1e-9 * np.ptp(d))
    e = d.copy()
    e[7000] = np.nan
    a, b = gaussian_filter1d(e, 700.0), _gaussian_dct(e, 700.0)
    assert np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(a[~np.isnan(a)], b[~np.isnan(b)])
    e[12000], e[16000] = np.inf, -np.inf                         # +inf / -inf reach as in the direct sum
    for sigma in (700.0, 30000.0):
        a, b = gaussian_filter1d(e, sigma), _gaussian_dct(e, sigma)
        for kind in (np.isnan, np.isposinf, np.isneginf):
            assert np.array_equal(kind(a), kind(b)), (sigma, kind)
    x = SignalData(data=rng.standard_normal((2, 5000)).astype(np.float32), fs=1000.0, channels=[1, 2])
    y = run(x, method="Gaussian", sigma_ms=1e9)                  # used to hang
    assert np.allclose(y.data, x.data.mean(axis=1, keepdims=True), atol=1e-6)
    long = SignalData(data=np.zeros((1, 30000 * 60), np.float32), fs=30000.0, channels=[1])
    assert run(long, method="Gaussian", sigma_ms=2000.0).data.shape == long.data.shape   # radius 240000 samples


def test_each_setting_shows_for_its_methods():
    fields = {f.name: f for f in P.describe(SPEC.params_cls)}
    seen = {m: {n for n, f in fields.items() if f.shown(from_dict(SPEC.params_cls, {"method": m}))}
            for m in ("Median", "Gaussian", "Savitzky-Golay")}
    assert seen == {"Median": {"method", "window_ms"}, "Gaussian": {"method", "sigma_ms"},
                    "Savitzky-Golay": {"method", "window_ms", "order"}}
