"""Whitening: identity covariance on clean data."""
import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.warnings import collect
from nims.framework.datatype import SignalData

load_plugins()
FS = 1000.0


def run(name, inputs, **params):
    spec = PROCESSORS[name]
    with collect() as w:
        out = spec.run(spec.params_cls(**params), inputs)
    return out, w.messages


def expect_error(fn, *fragments):
    try:
        fn()
    except ValueError as e:
        for f in fragments:
            assert f in str(e), (f, str(e))
        return
    raise AssertionError("ValueError expected")


# --- whitening ------------------------------------------------------------------------------------
def test_whitening_identity_covariance_on_clean_data():
    rng = np.random.default_rng(4)
    n = 20000
    mix = rng.normal(size=(4, 4))
    data = mix @ rng.normal(size=(4, n)) + 10.0
    data[:, 5000:6000] += 500 * rng.normal(size=(4, 1000))               # artifact, marked bad
    bad = rng.normal(size=n) * 7
    x = SignalData(data=np.vstack([data, bad]), fs=FS, channels=[1, 2, 3, 4, 5], bad_channels=[5],
                   bad_intervals=[[5.0, 6.0]])
    out, _ = run("Whitening", {"in": x}, epsilon=0.0)
    y = out["out"].data
    keep = np.ones(n, bool)
    keep[5000:6000] = False
    cov = np.cov(y[:4, keep])
    assert np.allclose(cov, np.eye(4), atol=1e-3), cov
    W = y[:4, keep] @ np.linalg.pinv(data[:, keep] - data[:, keep].mean(axis=1, keepdims=True))
    assert np.allclose(W, W.T, atol=1e-3)                                 # ZCA: symmetric matrix
    assert np.array_equal(y[4], bad.astype(np.float32))
    dep = SignalData(data=np.vstack([data[:2], data[0] + data[1]]), fs=FS, channels=[1, 2, 3])
    expect_error(lambda: run("Whitening", {"in": dep}, epsilon=0.0), "linearly dependent")
    out, _ = run("Whitening", {"in": dep}, epsilon=1e-3)
    assert np.isfinite(out["out"].data).all()


# --- a long signal still in its file (large recordings) -----------------------------------------------------
def test_whitening_a_signal_in_its_file_equals_the_whole_computation_bit_for_bit():
    from nims.framework.datatype.lazy import ComputedArray
    from nims.modules.processor.preprocess import whitening as w_module
    from tests.helpers.in_file import in_file
    rng = np.random.default_rng(2)
    mix = rng.normal(size=(5, 5))
    data = (mix @ rng.normal(size=(5, 23_000)) * 30).astype(np.float32)
    x = SignalData(data=data, fs=1000.0, channels=[1, 2, 3, 4, 5], bad_channels=[4],
                   bad_intervals=[[3.0, 4.5]])
    chunk = w_module.CHUNK
    w_module.CHUNK = 4000
    try:
        whole, _ = run("Whitening", {"in": x})
        with in_file(x, piece_bytes=5 * 4 * 1500) as y:
            parts, _ = run("Whitening", {"in": y})
            assert isinstance(parts["out"].data, ComputedArray)
            np.testing.assert_array_equal(np.asarray(parts["out"].data), whole["out"].data)
            np.testing.assert_array_equal(parts["out"].data[[3, 1], 3999:8001], whole["out"].data[[3, 1], 3999:8001])
    finally:
        w_module.CHUNK = chunk
