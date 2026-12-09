"""Extended Infomax ICA: learns from every clean sample, separates sub- and super-Gaussian sources, removes the
components FastICA artifact removal would (same settings, outputs and window)."""
import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.warnings import collect
from nims.framework.datatype import SignalData

load_plugins()
FS = 1000.0
NAME = "Extended Infomax ICA"


def run(inputs, **params):
    spec = PROCESSORS[NAME]
    with collect() as w:
        out = spec.run(spec.params_cls(**params), inputs)
    return out, w.messages


def _mixture(n=20000):
    """4 channels: a sine and a sawtooth (sub-Gaussian), Laplace noise (super-Gaussian) and blinks, mixed; channel 5
    is an EOG channel (bad: not fitted)."""
    rng = np.random.default_rng(3)
    t = np.arange(n) / FS
    sources = np.vstack([np.sin(2 * np.pi * 7 * t), ((t * 3) % 1) - 0.5, rng.laplace(size=n) * 0.5])
    blink = np.zeros(n)
    for c in rng.integers(500, n - 500, 15):
        blink[c - 150:c + 150] += np.hanning(300) * 8
    A = rng.normal(size=(4, 4))
    brain = A[:, :3] @ sources
    eog = blink + 0.2 * rng.normal(size=n)
    x = SignalData(data=np.vstack([brain + A[:, 3:] @ blink[None, :], eog]), fs=FS, channels=[1, 2, 3, 4, 5],
                   channel_names=["", "", "", "", "EOG"], bad_channels=[5], bad_intervals=[[2.0, 3.0]])
    return x, brain, blink, sources


def test_every_clean_sample_and_the_blink_removed():
    x, brain, blink, sources = _mixture()
    out, _ = run({"in": x}, ref_channel="eog", threshold=0.7)
    step = out["out"].history[-1]
    assert step["op"] == NAME and step["fit_samples"] == 20000 - 1000      # every sample outside the bad second
    assert step["removed"] and len(step["removed"]) == 1
    y = out["out"].data
    for i in range(4):
        assert abs(np.corrcoef(y[i], blink)[0, 1]) < 0.05
        err = (y[i] - y[i].mean()) - (brain[i] - brain[i].mean())
        assert np.sqrt(np.mean(err ** 2)) < 0.1 * (x.data[i] - brain[i]).std()
    assert np.array_equal(y[4], x.data[4].astype(np.float32))              # bad channel untouched
    src = out["sources"].data
    clean = np.ones(x.n_samples, bool)
    clean[2000:3000] = False
    assert np.allclose(src[:, clean].std(axis=1), 1.0, atol=1e-4)            # unit variance where it learned
    # each true source (sub-Gaussian sine and sawtooth, super-Gaussian noise, blinks) is one component
    truth = np.vstack([sources, blink])
    r = np.abs(np.corrcoef(np.vstack([src, truth]))[:4, 4:])
    assert (r.max(axis=0) > 0.98).all() and sorted(r.argmax(axis=0)) == [0, 1, 2, 3]
    again, _ = run({"in": x}, ref_channel="5", threshold=0.7)
    assert np.array_equal(again["out"].data, y)                             # deterministic


def test_fewer_components_and_errors():
    x, _brain, blink, _sources = _mixture()
    out, warns = run({"in": x}, n_components=2, remove="1")
    assert out["sources"].n_channels == 2 and out["out"].history[-1]["removed"] == ["IC1"]
    summed = SignalData(data=np.vstack([x.data[:2], x.data[0] + x.data[1]]), fs=FS, channels=[1, 2, 3])
    out, warns = run({"in": summed})                           # a channel that is the sum of two others: 2 signals
    assert out["sources"].n_channels == 2 and any("only 2 independent signals" in w for w in warns), warns


def test_after_an_average_reference():
    """An average reference leaves one fewer independent signal than channels (their sum is zero): both ICA blocks
    with the default (one component per good channel) use one fewer, say so, and still remove what is asked."""
    from nims.framework.core.params import from_dict
    rng = np.random.default_rng(0)
    n = 20000
    s = np.vstack([np.sin(np.arange(n) / 7.0), np.sign(np.sin(np.arange(n) / 31.0)), rng.laplace(size=(6, n))])
    x = SignalData(data=(rng.normal(size=(8, 8)) @ s).astype(np.float32), fs=FS, channels=list(range(1, 9)))
    car = PROCESSORS["Re-reference"]
    y = car.run(from_dict(car.params_cls, {"method": "CAR (mean)"}), {"in": x})["out"]
    for name in (NAME, "FastICA artifact removal"):
        spec = PROCESSORS[name]
        with collect() as w:
            out = spec.run(from_dict(spec.params_cls, {"remove": "1"}), {"in": y})
        assert out["sources"].n_channels == 7 and any("only 7 independent signals" in m for m in w.messages), name
        assert np.isfinite(np.asarray(out["out"].data)).all() and out["out"].history[-1]["removed"] == ["IC1"]
    with collect() as w:                                       # the raw channels: all 8, nothing said
        out = PROCESSORS[NAME].run(from_dict(PROCESSORS[NAME].params_cls, {}), {"in": x})
    assert out["sources"].n_channels == 8 and not any("independent" in m for m in w.messages)
    # the editor's component list (ticks in the window) has as many entries as the block fits
    from nims.modlib.internal.preprocess.ica_common import component_options
    assert len(component_options({"in": y}, from_dict(PROCESSORS[NAME].params_cls, {}))) == 7
    assert len(component_options({"in": x}, from_dict(PROCESSORS[NAME].params_cls, {}))) == 8
    # a channel far larger than the others (a TTL in µV) hides none of them
    big = np.array(x.data, copy=True)
    big[0] = np.where(np.arange(n) % 1000 < 100, 5e6, 0.0)
    with collect() as w:
        out = PROCESSORS[NAME].run(from_dict(PROCESSORS[NAME].params_cls, {}), {"in": x.derive(big)})
    assert out["sources"].n_channels == 8 and not any("independent" in m for m in w.messages)
    # 2 channels averaged: one signal left, not enough for ICA (said, no crash)
    two = car.run(from_dict(car.params_cls, {}), {"in": SignalData(data=x.data[:2], fs=FS, channels=[1, 2])})["out"]
    for name in (NAME, "FastICA artifact removal"):
        spec = PROCESSORS[name]
        try:
            spec.run(from_dict(spec.params_cls, {}), {"in": two})
            raise AssertionError(name)
        except ValueError as e:
            assert "at least 2 independent signals" in str(e), (name, e)
    # mV of DC before a high-pass (per channel, or common) on signals of ~10 µV: float32 rounding leaves a rest in
    # the channels' sum after the reference — still one fewer; a bridged pair (same channel twice) one more fewer
    from nims.modlib.internal.preprocess.ica_common import signal_count

    def sig(d):
        return SignalData(data=np.asarray(d).astype(np.float32), fs=FS, channels=list(range(1, len(d) + 1)))

    local = 10.0 * np.asarray(x.data, np.float64)
    for dc in (rng.uniform(-20000, 20000, (8, 1)), np.full((8, 1), 5000.0)):
        raw = sig(local + dc)
        assert signal_count(car.run(from_dict(car.params_cls, {}), {"in": raw})["out"]) == 7 and signal_count(raw) == 8
        bridged = local + dc
        bridged[1] = bridged[0]
        assert signal_count(car.run(from_dict(car.params_cls, {}), {"in": sig(bridged)})["out"]) == 6
    # not averaged, only cancelling: an opposite pair (a dipole, a differential aux pair in V) keeps both signals
    s = rng.normal(size=n)
    assert signal_count(sig([1500 * s + rng.normal(size=n), -1500 * s + rng.normal(size=n)])) == 2
    aux = np.vstack([1e6 * s + 100 * rng.normal(size=n), -1e6 * s + 100 * rng.normal(size=n),
                     10 * rng.normal(size=(6, n))])
    assert signal_count(sig(aux)) == 8
