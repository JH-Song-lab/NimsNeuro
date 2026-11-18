"""Resample block: down and up, anti-alias, rational rates, matching another signal."""
import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core.params import from_dict
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.warnings import collect
from nims.framework.datatype import SignalData

load_plugins()


def run(name, inputs, **params):
    spec = PROCESSORS[name]
    return spec.run(from_dict(spec.params_cls, params), inputs)


def sig(name, x, **params):
    return run(name, {"in": x}, **params)["out"]


def tones(freqs, fs=20000.0, seconds=1.0, t0=0.0):
    t = np.arange(int(fs * seconds)) / fs
    data = np.stack([np.sin(2 * np.pi * f * t) for f in freqs]).astype(np.float32)
    return SignalData(data=data, fs=fs, channels=list(range(1, len(freqs) + 1)), t0=t0)


def rms(a):
    a = np.asarray(a, float)
    n = a.shape[-1]
    return np.sqrt(np.mean(a[..., n // 5: -n // 5] ** 2, axis=-1))  # middle 60 %: no edge effects


# --- Resample ----------------------------------------------------------------------------------
def test_resample_down_and_up_keeps_a_sine():
    x = tones([20.0, 60.0], fs=1000.0, seconds=2.0, t0=3.5)
    x.event_times, x.event_labels = np.array([4.0, 4.5]), ["a", "b"]
    x.bad_intervals, x.bad_channels = [[4.1, 4.2]], [2]
    x.channel_names = ["ch A", "ch B"]
    down = sig("Resample", x, target_fs=250.0)
    assert down.fs == 250.0 and down.n_samples == 500 and down.t0 == 3.5
    t = down.time() - 3.5
    assert np.allclose(down.data[0, 50:-50], np.sin(2 * np.pi * 20 * t[50:-50]), atol=0.01)
    back = sig("Resample", down, target_fs=1000.0)
    assert back.fs == 1000.0 and back.n_samples == x.n_samples and back.t0 == 3.5
    assert np.allclose(back.data[:, 200:-200], x.data[:, 200:-200], atol=0.01)
    for y in (down, back):
        assert list(y.event_times) == [4.0, 4.5] and y.event_labels == ["a", "b"]
        assert y.bad_intervals == [[4.1, 4.2]] and y.bad_channels == [2]
        assert y.channels == [1, 2] and y.channel_names == ["ch A", "ch B"]
    assert back.history[-1]["up"] == 4 and back.history[-1]["down"] == 1


def test_resample_anti_alias_and_rational_rates():
    x = tones([50.0, 400.0], fs=1000.0, seconds=2.0)
    y = sig("Resample", x, target_fs=300.0)        # 400 Hz is above the new Nyquist (150 Hz): removed
    assert y.fs == 300.0
    r = rms(y.data) / rms(x.data)
    assert r[0] > 0.95 and r[1] < 0.01
    tdt = tones([10.0], fs=24414.0625, seconds=1.0)
    y = sig("Resample", tdt, target_fs=1000.0)
    assert y.fs == 1000.0 and (y.history[-1]["up"], y.history[-1]["down"]) == (128, 3125)
    with collect() as w:
        y = sig("Resample", x, target_fs=1234.5678)
    assert any("achieved" in m for m in w.messages) and abs(y.fs - 1234.5678) < 1.0
    for bad in (0.0, -5.0):
        try:
            sig("Resample", x, target_fs=bad)
            raise AssertionError("no error")
        except ValueError:
            pass


def test_resample_matches_another_signal():
    x = tones([30.0], fs=1000.0, seconds=1.0)
    other = tones([1.0], fs=1500.0, seconds=0.5)
    y = run("Resample", {"in": x, "match": other}, target_fs=1.0)["out"]
    assert y.fs == 1500.0 and y.n_samples == 1500 and y.history[-1]["rate_from"] == "match"
    same = run("Resample", {"in": x, "match": x})["out"]
    assert same.fs == 1000.0 and np.array_equal(same.data, x.data)
    # the rate setting is hidden while the match input is connected
    spec = PROCESSORS["Resample"]
    f = next(f for f in __import__("nims.framework.core.params", fromlist=["describe"]).describe(spec.params_cls))
    p = spec.params_cls()
    assert f.shown(p, {"in", "match"}) is False and f.shown(p, {"in"}) is True
    assert spec.category == "Data Editor" and "match" in spec.optional_inputs()
