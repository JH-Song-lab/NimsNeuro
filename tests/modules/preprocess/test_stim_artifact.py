"""Stim artifact removal: only the window around each stimulus is replaced; events input, labels, methods."""
import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.warnings import collect
from nims.framework.datatype import EventData, SignalData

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


# --- stimulation artifact removal --------------------------------------------------------------
def test_stim_linear_replaces_window_only():
    n = 2000
    base = np.vstack([np.linspace(0, 10, n), np.linspace(5, -5, n)])     # straight lines
    data = base.copy()
    pulses = [500, 1200]
    for s in pulses:
        data[:, s - 1:s + 4] += 1000.0                                    # artifact: 1 ms before, 3 ms after
    x = SignalData(data=data, fs=FS, channels=[1, 2], t0=2.0, event_times=2.0 + np.array(pulses) / FS,
                   event_labels=["stim", "stim"])
    out, _ = run("Stim artifact removal", {"in": x, "events": None}, before_ms=1.0, after_ms=3.0)
    y = out["out"].data
    assert np.allclose(y, base, atol=1e-3)                                # line restored inside the windows
    outside = np.ones(n, bool)
    for s in pulses:
        outside[s - 1:s + 4] = False
    assert np.array_equal(y[:, outside], data[:, outside].astype(np.float32))


def test_stim_events_input_labels_overlap_edges_and_methods():
    n = 1000
    data = np.ones((2, n)) * 3.0
    data[:, 100:110] = 50.0
    data[:, 0:3] = 50.0
    data[:, -2:] = 50.0
    ev = EventData(times=np.array([0.0, 0.102, 0.106, 0.999, 0.5]), labels=["s", "s", "s", "s", "tone"])
    x = SignalData(data=data, fs=FS, channels=[1, 2])
    for method in ["Linear interpolation", "Cubic (smooth join)", "Mean of surrounding samples"]:
        out, warns = run("Stim artifact removal", {"in": x, "events": ev}, before_ms=2.0, after_ms=3.0,
                         labels="s", method=method, context_ms=2.0)
        assert np.allclose(out["out"].data, 3.0), method                 # merged train + both edges filled
        assert any("start/end" in w for w in warns)
        assert out["out"].history[-1]["windows"] == 3                    # 0.102 / 0.106 joined
    out, _ = run("Stim artifact removal", {"in": x, "events": ev}, before_ms=0.0, after_ms=0.0, method="Zero",
                 labels="tone")
    assert out["out"].data[0, 500] == 0 and out["out"].data[0, 499] == 3 and out["out"].data[0, 501] == 3
    expect_error(lambda: run("Stim artifact removal", {"in": x, "events": ev}, labels="nope"), "nope", "tone")
    expect_error(lambda: run("Stim artifact removal", {"in": x, "events": None}), "no stimulation events")
