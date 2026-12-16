"""Oscillation events block: ripple-like bursts at known times are found; thresholds, artifacts, events, window."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402

from nims.modlib.internal.spectral.oscillation_events import cycles_and_frequency, find_events  # noqa: E402
from nims.framework.core import load_plugins  # noqa: E402
from nims.framework.core.params import from_dict  # noqa: E402
from nims.framework.core.registry import PROCESSORS  # noqa: E402
from nims.framework.datatype import SignalData  # noqa: E402
from nims.framework.datatype.annotations import annotate  # noqa: E402
from nims.framework.core.block_plot import plot_of  # noqa: E402

load_plugins()
FS = 2000.0
NAME = "Oscillation events"
TIMES = np.arange(1.0, 59.0, 3.0)                 # 20 ripples


def signals(seconds=60.0, seed=0, amp=8.0):
    """ch1: noise + a 180 Hz ripple (Gaussian envelope, SD 10 ms) at each of TIMES; ch2: noise only."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * FS)) / FS
    ripples = sum(amp * np.exp(-0.5 * ((t - c) / 0.010) ** 2) for c in TIMES) * np.sin(2 * np.pi * 180 * t)
    data = np.vstack([rng.normal(0, 1, len(t)) + ripples, rng.normal(0, 1, len(t))])
    return SignalData(data=data.astype(np.float32), fs=FS, channels=[1, 2], t0=10.0)


def run(x, **params):
    spec = PROCESSORS[NAME]
    return spec.run(from_dict(spec.params_cls, params), {"in": x})


def test_find_events_and_cycles():
    e = np.zeros(1000)
    e[100:130] = 4.0                                  # 30 samples above → kept
    e[95:100] = e[130:135] = 1.5                      # edges above the edge level
    e[500:503] = 4.0                                  # too short
    e[700:720], e[725:745] = 4.0, 4.0                 # joined over a 5-sample gap
    found = find_events(e, 1000.0, 3.0, 1.0, 10.0, 0.0, 10.0)
    assert found[0][0] == 95 and found[0][2] == 135 and 100 <= found[0][1] < 130
    assert len(found) == 2 and found[1][0] == 700 and found[1][2] == 745
    assert [b - a for a, _, b in find_events(e, 1000.0, 3.0, 1.0, 10.0, 30.0, 0.0)] == [20, 20]   # not joined
    assert len(find_events(e, 1000.0, 3.0, 1.0, 10.0, 30.0, 10.0)) == 0          # both longer than 30 ms
    y = np.sin(2 * np.pi * 10 * np.arange(0, 1, 0.001))
    cyc, f = cycles_and_frequency(y, 1000.0)
    assert abs(cyc - 10) <= 1 and abs(f - 10) < 0.3


def test_ripples_found_on_their_channel():
    out = run(signals())
    df = out["table"].df
    one = df[df["channel"] == 1]
    assert len(one) == len(TIMES)
    assert np.allclose(one["peak_s"], TIMES + 10.0, atol=0.005)             # t0 = 10 s
    assert ((one["duration_ms"] > 15) & (one["duration_ms"] < 80)).all()
    assert np.allclose(one["frequency_hz"], 180, atol=10) and (one["peak_sd"] > 3).all()
    # pure noise also crosses 3 SD for 15 ms now and then (the envelope of band-passed noise is Rayleigh), but its
    # events are weak: a stricter level keeps every ripple and none of the noise
    two = df[df["channel"] == 2]
    assert two["peak_sd"].mean() < 0.5 * one["peak_sd"].mean()
    strict = run(signals(), detect_sd=8.0)["table"].df
    assert len(strict[strict["channel"] == 1]) == len(TIMES) and len(strict[strict["channel"] == 2]) == 0
    ev = out["events"]
    assert set(ev.labels) == {"event"} and ev.n_events == len(df)
    assert ev.event_channels == [c for _, c in sorted(zip(df["peak_s"], df["channel"]), key=lambda r: r[0])]
    start = run(signals(), channels="1", time_at="Start", label="ripple")["events"]
    assert set(start.labels) == {"ripple"} and np.all(start.times < TIMES + 10.0)
    summary = run(signals(), rows="per channel (summary)")["table"].df
    assert list(summary["events"])[0] == len(TIMES) and abs(summary["events_per_min"].iloc[0] - 20 / 1.0) < 1.5
    # one event list from the mean of both channels (the ripples are still there, at half size)
    mean = run(signals(amp=16.0), combine="Mean of the chosen channels")["table"].df
    assert set(mean["channel"]) == {"mean of 1, 2"} and len(mean) == len(TIMES)
    mean_ev = run(signals(amp=16.0), combine="Mean of the chosen channels")["events"]
    assert set(mean_ev.event_channels) == {None}  # a mean of channels belongs to no single channel


def test_thresholds_artifacts_and_errors():
    x = signals()
    strict = run(x, channels="1", detect_sd=50.0)["table"].df
    assert len(strict) == 0
    cut = run(annotate(x, intervals=[[10.0 + 3.5, 10.0 + 20.0]]), channels="1")["table"].df
    assert len(cut) == len(TIMES) - 6                                       # 4, 7, 10, 13, 16, 19 s are inside
    for bad in (dict(band_lo=900.0, band_hi=1100.0), dict(detect_sd=2.0, edge_sd=3.0)):
        try:
            run(x, **bad)
            raise AssertionError(f"{bad} must be refused")
        except ValueError:
            pass
    view = plot_of(run(x)["table"])
    assert view.names == [1, 2] and len(view.events[0]) == len(TIMES) and len(view.snippets[0]) == len(TIMES)
