"""Line noise removal: regression keeps the signal, notch bank."""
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


def sine(f, n, fs=FS, amp=1.0, phase=0.0):
    return amp * np.sin(2 * np.pi * f * np.arange(n) / fs + phase)


# --- line noise removal --------------------------------------------------------------------------
def _hum_signal(f_line=60.0, seconds=20, drift=0.0):
    n = int(seconds * FS)
    rng = np.random.default_rng(2)
    clean = np.vstack([sine(10, n) + 0.1 * rng.normal(size=n), sine(23, n, amp=0.5) + 0.1 * rng.normal(size=n)])
    hum = sine(f_line + drift, n, amp=5.0) + sine(2 * (f_line + drift), n, amp=2.0, phase=1.0)
    return clean, clean + hum[None, :] * np.array([[1.0], [0.5]])


def _power_at(y, f):
    spec = np.abs(np.fft.rfft(y, axis=-1)) ** 2
    freqs = np.fft.rfftfreq(y.shape[-1], 1 / FS)
    return spec[:, np.argmin(np.abs(freqs - f))]


def test_line_noise_regression_removes_hum_keeps_signal():
    clean, noisy = _hum_signal(drift=0.02)
    x = SignalData(data=noisy, fs=FS, channels=[1, 2])
    out, _ = run("Line noise removal", {"in": x}, freq=60.0, harmonics=3)
    y = out["out"].data
    assert np.all(_power_at(y, 60) < 1e-3 * _power_at(noisy, 60))
    assert np.all(_power_at(y, 120) < 1e-2 * _power_at(noisy, 120))
    err = np.sqrt(np.mean((y - clean) ** 2, axis=1))
    assert np.all(err < 0.05), err                                        # 10 / 23 Hz and noise kept
    assert np.allclose(_power_at(y, 10)[0], _power_at(clean, 10)[0], rtol=0.01)


def test_line_noise_notch_bank():
    clean, noisy = _hum_signal(f_line=50.0)
    x = SignalData(data=noisy, fs=FS, channels=[1, 2])
    out, _ = run("Line noise removal", {"in": x}, freq=50.0, harmonics=2, method="Notch filter bank (zero phase)")
    y = out["out"].data[:, 1000:-1000]
    assert np.all(_power_at(y, 50) < 1e-3 * _power_at(noisy[:, 1000:-1000], 50))
    err = np.sqrt(np.mean((y - clean[:, 1000:-1000]) ** 2, axis=1))
    assert np.all(err < 0.1), err
    out, warns = run("Line noise removal", {"in": x}, freq=50.0, harmonics=12)   # 500+ Hz skipped
    assert any("Nyquist" in w for w in warns)
