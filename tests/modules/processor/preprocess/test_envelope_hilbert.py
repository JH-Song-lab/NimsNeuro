"""Envelope and Hilbert (amplitude & phase) blocks."""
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


def sine(f, n, fs=FS, amp=1.0, phase=0.0):
    return amp * np.sin(2 * np.pi * f * np.arange(n) / fs + phase)


# --- envelope / Hilbert ----------------------------------------------------------------------------
def test_envelope_methods():
    fs, n = 10000.0, 50000                                                # 100 samples per carrier cycle
    carrier = sine(100, n, fs=fs)
    am = 1.0 + 0.5 * sine(2, n, fs=fs)
    x = SignalData(data=np.vstack([am * carrier + 4.0, -am * carrier]), fs=fs, channels=[1, 2])
    rect, _ = run("Envelope", {"in": x}, method="Rectify |x|", remove_mean=False)
    assert np.allclose(rect["out"].data[1], np.abs(am * carrier), atol=1e-5)
    rms, _ = run("Envelope", {"in": x}, method="RMS (moving window)", window_ms=50.0)
    core = slice(5000, -5000)
    assert np.allclose(rms["out"].data[:, core], am[core] / np.sqrt(2), atol=0.01)
    lp, _ = run("Envelope", {"in": x}, method="Rectify + low-pass", cutoff_hz=10.0)
    assert lp["out"].data.min() >= 0
    assert np.allclose(lp["out"].data[:, core], am[core] * 2 / np.pi, atol=0.01)   # mean of |sin| = 2/pi


def test_hilbert_amplitude_and_phase():
    n = 4000
    t = np.arange(n) / FS
    x = SignalData(data=np.vstack([3.0 * np.cos(2 * np.pi * 8 * t), 3.0 * np.cos(2 * np.pi * 8 * t) + sine(80, n)]),
                   fs=FS, channels=[1, 2])
    out, _ = run("Hilbert (amplitude & phase)", {"in": x})
    core = slice(200, -200)
    assert np.allclose(out["amplitude"].data[0, core], 3.0, atol=1e-2)
    expected = np.angle(np.exp(1j * 2 * np.pi * 8 * t))
    assert np.allclose(np.angle(np.exp(1j * (out["phase"].data[0, core] - expected[core]))), 0, atol=1e-2)
    band, _ = run("Hilbert (amplitude & phase)", {"in": x}, low=4.0, high=12.0)
    assert np.allclose(band["amplitude"].data[1, 1000:-1000], 3.0, atol=0.02)   # 80 Hz filtered out
    assert np.allclose(band["phase"].data[1, 1000:-1000], out["phase"].data[0, 1000:-1000], atol=0.02)
    expect_error(lambda: run("Hilbert (amplitude & phase)", {"in": x}, low=12.0, high=4.0), "below High")
