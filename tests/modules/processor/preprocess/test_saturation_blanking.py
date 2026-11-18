"""Saturation blanking block: finds saturated stretches, widens and replaces them, per channel or on all."""
import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core.params import from_dict
from nims.framework.core.registry import PROCESSORS
from nims.framework.datatype import SignalData

load_plugins()
FS = 1000.0
NAME = "Saturation blanking"


def run(x, **params):
    spec = PROCESSORS[NAME]
    return spec.run(from_dict(spec.params_cls, params), {"in": x})["out"]


def clipped():
    """ch1: a sine clipped at +5000 µV between 1.0 and 1.2 s; ch2: a small clean sine."""
    t = np.arange(int(3 * FS)) / FS
    a = 100 * np.sin(2 * np.pi * 5 * t)
    a[1000:1200] = 5000.0
    b = 50 * np.sin(2 * np.pi * 7 * t)
    return SignalData(data=np.vstack([a, b]).astype(np.float32), fs=FS, channels=[1, 2])


def test_level_blanks_only_the_saturated_channel_and_widens():
    x = clipped()
    out = run(x, level_uv=4000.0, before_ms=10.0, after_ms=20.0, method="Linear interpolation")
    assert np.abs(out.data[0]).max() < 200                       # the plateau is gone
    np.testing.assert_array_equal(out.data[1], x.data[1])        # the clean channel is untouched
    np.testing.assert_array_equal(out.data[0, :990], x.data[0, :990])
    np.testing.assert_array_equal(out.data[0, 1221:], x.data[0, 1221:])
    assert not np.array_equal(out.data[0, 990:1000], x.data[0, 990:1000])     # the 10 ms before it, too
    step = out.history[-1]
    assert step["op"] == NAME and step["stretches"] == 1 and step["saturated_samples"] == {1: 200}
    assert np.array_equal(x.data[0, 1000:1200], np.full(200, 5000.0, np.float32))  # input not changed in place
    assert out.bad_intervals == []


def test_every_channel_direction_own_limit_and_bad_intervals():
    x = clipped()
    both = run(x, level_uv=4000.0, before_ms=0.0, after_ms=0.0, method="Zero", blank="Every channel",
               mark_bad=True)
    assert np.all(both.data[:, 1000:1200] == 0) and np.any(both.data[1, :1000] != 0)
    assert len(both.bad_intervals) == 1 and np.allclose(both.bad_intervals[0], [1.0, 1.2])
    neg = run(x, level_uv=4000.0, direction="Negative only")          # nothing goes below −4000 µV
    np.testing.assert_array_equal(neg.data, x.data)
    own = run(x, mode="Flat at the channel's limit", percent=99.0, before_ms=0.0, after_ms=0.0, method="Zero")
    assert np.all(own.data[0, 1000:1200] == 0)
    np.testing.assert_array_equal(own.data[1], x.data[1])     # the top of a clean sine is not flat: left alone
    assert own.history[-1]["saturated_samples"] == {1: 200}
    try:
        run(x, level_uv=0.0)
        raise AssertionError("a level of 0 must be refused")
    except ValueError as e:
        assert "above 0" in str(e)


def test_bad_channels_are_left_alone():
    from nims.framework.datatype.annotations import annotate
    x = annotate(clipped(), channels=[1])
    out = run(x, level_uv=4000.0)
    np.testing.assert_array_equal(out.data, x.data)
