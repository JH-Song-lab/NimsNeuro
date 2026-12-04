"""Entropy & complexity: the measures on signals of known regularity (Lempel-Ziv checked against the textbook
algorithm), the block's windows and artifacts, the window."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402

from nims.modlib.internal.complexity import (hjorth, lempel_ziv, lz76_phrases, permutation_entropy, sample_entropy,  # noqa: E402
                                      spectral_entropy)
from nims.framework.core import load_plugins  # noqa: E402
from nims.framework.core.params import from_dict  # noqa: E402
from nims.framework.core.registry import PROCESSORS  # noqa: E402
from nims.framework.datatype import SignalData  # noqa: E402
from nims.framework.datatype.annotations import annotate  # noqa: E402
from nims.framework.core.block_plot import plot_of  # noqa: E402

load_plugins()
FS = 1000.0
NAME = "Entropy & complexity"


def textbook_lz(s):
    """Kaspar & Schuster 1987, the quadratic loop."""
    n = len(s)
    c, i, k, l, k_max = 1, 0, 1, 1, 1
    while True:
        if s[i + k - 1] == s[l + k - 1]:
            k += 1
            if l + k > n:
                c += 1
                break
        else:
            k_max = max(k, k_max)
            i += 1
            if i == l:
                c += 1
                l += k_max
                if l + 1 > n:
                    break
                i, k, k_max = 0, 1, 1
            else:
                k = 1
    return c


def test_measures_order_noise_above_rhythm():
    rng = np.random.default_rng(0)
    noise = rng.normal(size=5000)
    t = np.arange(5000) / FS
    sine = np.sin(2 * np.pi * 10 * t)
    assert abs(sample_entropy(noise, 2, 0.2) - 2.2) < 0.15 and sample_entropy(sine, 2, 0.2 * np.std(sine)) < 0.3
    assert permutation_entropy(noise) > 0.99 and permutation_entropy(sine) < 0.6
    assert spectral_entropy(noise, FS) > 0.95 and spectral_entropy(sine, FS) < 0.2
    assert 0.9 < lempel_ziv(noise) < 1.1 and lempel_ziv(sine) < 0.1
    act, mob, comp = hjorth(sine)
    assert abs(act - 0.5) < 0.01 and abs(mob - 2 * np.pi * 10 / FS) < 1e-3 and abs(comp - 1) < 0.01
    assert hjorth(noise)[2] > 1.1
    for trial in range(200):                                       # the fast LZ count = the textbook loop
        n = int(rng.integers(2, 200))
        s = (rng.random(n) < rng.uniform(0.1, 0.9)).astype(int).tolist()
        if trial % 3 == 0:
            per = int(rng.integers(1, 6))
            s = (s[:per] * (n // per + 1))[:n]
        assert lz76_phrases(s) == textbook_lz(s)


def signals(seconds=20.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * FS)) / FS
    data = np.vstack([rng.normal(0, 1, len(t)), np.sin(2 * np.pi * 8 * t) + 0.05 * rng.normal(0, 1, len(t))])
    return SignalData(data=data.astype(np.float32), fs=FS, channels=[1, 2])


def run(x, **params):
    spec = PROCESSORS[NAME]
    return spec.run(from_dict(spec.params_cls, params), {"in": x})["table"]


def test_block_whole_windows_and_artifacts():
    x = signals()
    df = run(x).df
    assert list(df["channel"]) == [1, 2]
    for col in ("sample_entropy", "permutation_entropy", "spectral_entropy", "lempel_ziv", "hjorth_mobility"):
        assert df[col].iloc[0] > df[col].iloc[1], col                 # noise is more irregular than the rhythm
    only = run(x, sample=False, spectral=False, lz=False, hjorth=False).df
    assert list(only.columns) == ["channel", "permutation_entropy"]
    win = run(x, window_s=2.0, step_s=1.0).df
    assert len(win) == 2 * 19 and win["window_start_s"].iloc[1] == 1.0 and win["window_end_s"].iloc[0] == 2.0
    cut = run(annotate(x, intervals=[[5.0, 7.0]]), window_s=2.0).df       # 4–6 and 6–8 s overlap it
    assert len(cut) == 2 * (10 - 2) and not ((cut["window_start_s"] < 7.0) & (cut["window_end_s"] > 5.0)).any()
    whole = run(annotate(x, intervals=[[5.0, 7.0]])).df                # measured per clean stretch, averaged
    assert abs(whole["permutation_entropy"].iloc[0] - df["permutation_entropy"].iloc[0]) < 0.01
    assert list(run(annotate(x, channels=[2])).df["channel"]) == [1]
    for bad in (dict(sample=False, permutation=False, spectral=False, lz=False, hjorth=False), dict(window_s=100.0)):
        try:
            run(x, **bad)
            raise AssertionError(f"{bad} must be refused")
        except ValueError:
            pass
    view = plot_of(run(x, window_s=5.0))
    assert view.windowed and view.values["lempel_ziv"].shape == (2, 4)


def test_samples_that_are_not_numbers_are_left_out_like_bad_intervals():
    """NaN / inf samples: no normal-looking value from them; the whole recording equals the same gap as a bad interval."""
    from nims.framework.core.warnings import collect
    rng = np.random.default_rng(3)
    noise = rng.normal(size=4000)
    for f in (sample_entropy, permutation_entropy, lempel_ziv):
        bad = noise.copy()
        bad[100] = np.nan
        assert np.isnan(f(bad)), f.__name__
    bad = noise.copy()
    bad[100] = np.inf
    assert np.isnan(spectral_entropy(bad, FS)) and all(np.isnan(v) for v in hjorth(bad))
    x = signals()
    holed = x.data.copy()
    holed[0, 5000:7000] = np.nan                                    # channel 1, 5–7 s
    with collect() as warned:
        df = run(x.derive(holed)).df
    assert any("2000 sample(s) are not numbers" in m for m in warned.messages), warned.messages
    assert np.isfinite(df.drop(columns=["channel"]).to_numpy()).all()
    gap = run(annotate(x, intervals=[[5.0, 7.0]])).df                # the same samples as a bad interval
    np.testing.assert_allclose(df.iloc[0, 1:].to_numpy(float), gap.iloc[0, 1:].to_numpy(float))
    np.testing.assert_allclose(df.iloc[1, 1:].to_numpy(float), run(x).df.iloc[1, 1:].to_numpy(float))  # ch 2 as before
    win = run(x.derive(holed), window_s=2.0).df
    hit = (win["channel"] == 1) & (win["window_start_s"] < 7.0) & (win["window_end_s"] > 5.0)
    assert win[hit].drop(columns=["channel", "window_start_s", "window_end_s"]).isna().all().all()
    assert np.isfinite(win[~hit].drop(columns=["channel", "window_start_s", "window_end_s"]).to_numpy()).all()


def test_overlapping_windows_count_a_missing_sample_once():
    from nims.framework.core.warnings import collect
    x = signals()
    holed = x.data.copy()
    holed[0, 5000] = np.nan
    with collect() as warned:
        run(x.derive(holed), window_s=2.0, step_s=0.5)
    assert any("1 sample(s) are not numbers" in m for m in warned.messages), warned.messages
