"""Phase locking (PLV) block: locked, lagged, zero-lag mixed and independent channels; artifacts; window."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402

from nims.framework.core import load_plugins  # noqa: E402
from nims.framework.core.params import from_dict  # noqa: E402
from nims.framework.core.registry import PROCESSORS  # noqa: E402
from nims.framework.datatype import SignalData  # noqa: E402
from nims.framework.datatype.annotations import annotate  # noqa: E402
from nims.framework.core.block_plot import plot_of  # noqa: E402

load_plugins()
FS = 500.0
NAME = "Phase locking (PLV)"
ALPHA_ONLY = dict(delta=False, theta=False, alpha=True, beta=False, gamma=False, high_gamma=False)


def signals(seconds=60.0, seed=0):
    """ch1: a 10 Hz rhythm with a drifting phase; ch2: ch1's rhythm 90° later; ch3: ch1 + noise at zero lag;
    ch4: an independent 10 Hz rhythm (own phase drift)."""
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    t = np.arange(n) / FS
    drift = np.cumsum(rng.normal(0, 0.05, n))
    other = np.cumsum(rng.normal(0, 0.05, n))
    base = np.sin(2 * np.pi * 10 * t + drift)
    lag = np.sin(2 * np.pi * 10 * t + drift - np.pi / 2)
    noise = lambda: rng.normal(0, 0.3, n)                                  # noqa: E731
    data = np.vstack([base + noise(), lag + noise(), base + noise(), np.sin(2 * np.pi * 10 * t + other) + noise()])
    return SignalData(data=data.astype(np.float32), fs=FS, channels=[1, 2, 3, 4])


def run(x, **params):
    spec = PROCESSORS[NAME]
    return spec.run(from_dict(spec.params_cls, {**ALPHA_ONLY, **params}), {"in": x})["table"]


def test_plv_pli_wpli_and_phase():
    t = run(signals())
    df = t.df.set_index("pair")
    assert list(t.df.columns) == ["pair", "channel_a", "channel_b", "band", "f_lo", "f_hi", "plv", "pli", "wpli",
                                  "mean_phase_rad", "samples"]
    locked, mixed, free = df.loc["1–2"], df.loc["1–3"], df.loc["1–4"]
    assert locked["plv"] > 0.9 and locked["wpli"] > 0.9 and locked["pli"] > 0.9
    assert abs(locked["mean_phase_rad"] - np.pi / 2) < 0.15                 # ch1 leads by 90°
    assert mixed["plv"] > 0.9 and mixed["pli"] < 0.2 and mixed["wpli"] < 0.3   # zero lag: PLV high, PLI low
    assert free["plv"] < 0.3
    view = plot_of(t)
    assert view.plv.shape == (6, 1) and view.hist.shape == (6, 1, 36) and np.allclose(view.hist.sum(axis=2), 1)


def test_artifacts_reference_pairs_and_errors():
    x = signals(seconds=20.0)
    clean = run(x)
    cut = run(annotate(x, intervals=[[5.0, 10.0]]))
    assert cut.df["samples"].iloc[0] < clean.df["samples"].iloc[0] - 0.24 * x.n_samples
    assert list(run(annotate(x, channels=[4])).df["pair"]) == ["1–2", "1–3", "2–3"]
    ref = run(x, pair_mode="One channel vs others", reference="1")
    assert list(ref.df["pair"]) == ["1–2", "1–3", "1–4"]
    two = run(x, alpha=True, beta=True)
    assert set(two.df["band"]) == {"Alpha", "Beta"} and len(two.df) == 12
    try:
        run(x, alpha=False, high_gamma=True, high_gamma_lo=200.0, high_gamma_hi=260.0)
        raise AssertionError("a band above Nyquist must be refused")
    except ValueError as e:
        assert "half the sampling rate" in str(e)
