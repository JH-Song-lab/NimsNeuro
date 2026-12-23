"""Unit comparison block: template similarity within one input and between inputs, best matches, window."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402

from nims.modlib.internal.spike.unit_similarity import compare_templates  # noqa: E402
from nims.framework.core import load_plugins  # noqa: E402
from nims.framework.core.params import from_dict  # noqa: E402
from nims.framework.core.registry import PROCESSORS  # noqa: E402
from nims.framework.datatype import ClusterData  # noqa: E402
from nims.framework.core.block_plot import plot_of  # noqa: E402

load_plugins()
FS, PRE, POST = 30000.0, 30, 60
NAME = "Unit comparison"
T = (np.arange(PRE + POST) - PRE) / FS * 1000


def narrow(shift_ms=0.0, scale=1.0):
    return scale * (-100 * np.exp(-0.5 * ((T - shift_ms) / 0.15) ** 2) + 30 * np.exp(-0.5 * ((T - shift_ms - 0.4) / 0.25) ** 2))


def wide(shift_ms=0.0):
    return -60 * np.exp(-0.5 * ((T - shift_ms) / 0.4) ** 2) + 25 * np.exp(-0.5 * ((T - shift_ms - 1.2) / 0.5) ** 2)


def clusters(templates_by_channel: dict, n=40, seed=0, fs=FS):
    rng = np.random.default_rng(seed)
    waves, ch, lab = [], [], []
    for c, tpls in templates_by_channel.items():
        for k, tpl in enumerate(tpls):
            waves.append(tpl + rng.normal(0, 2.0, (n, len(tpl))))
            ch += [c] * n
            lab += [k] * n
    w = np.vstack(waves).astype(np.float32)
    return ClusterData(waveforms=w, spike_channel=np.array(ch), peak_index=np.arange(len(w)) * 600 + 100, pre=PRE,
                       post=POST, fs=fs, channels=sorted(templates_by_channel), labels=np.array(lab),
                       features=np.zeros((len(w), 0)), metrics=[], detection={"duration_s": 10.0})


def run(xs, **params):
    spec = PROCESSORS[NAME]
    return spec.run(from_dict(spec.params_cls, params), {"spikes": list(xs)})["table"]


def test_compare_templates():
    same = compare_templates(narrow(), narrow(), 6)
    assert same["correlation"] > 0.999 and same["lag"] == 0 and abs(same["p2p_ratio"] - 1) < 1e-9
    shifted = compare_templates(narrow(), narrow(shift_ms=0.1), 6)          # 0.1 ms = 3 samples at 30 kHz
    assert shifted["correlation"] > 0.999 and abs(shifted["lag"]) == 3
    assert compare_templates(narrow(), narrow(shift_ms=0.1), 0)["correlation"] < shifted["correlation"]
    big = compare_templates(narrow(scale=2.0), narrow(), 0)
    assert big["correlation"] > 0.999 and abs(big["p2p_ratio"] - 2) < 1e-6 and big["rms_diff"] > 10
    assert compare_templates(narrow(), wide(), 6)["correlation"] < 0.9


def test_within_one_input_and_between_two():
    x = clusters({1: [narrow(), wide()], 2: [narrow()]})
    df = run([x]).df                                                  # same channel only: just 1/0 × 1/1
    assert list(zip(df["unit_a"], df["unit_b"])) == [("1/0", "1/1")] and "best_match" not in df.columns
    assert len(run([x], pairs="Any channel").df) == 3
    # session 2: the same neurons, unit numbers swapped and slightly shifted
    y = clusters({1: [wide(0.05), narrow(0.05)], 2: [narrow()]}, seed=1)
    t = run([x, y])
    df = t.df
    assert set(df["input_a"]) == {1} and set(df["input_b"]) == {2}            # between inputs only
    best = df[df["best_match"]]
    assert set(zip(best["unit_a"], best["unit_b"])) == {("in1 1/0", "in2 1/1"), ("in1 1/1", "in2 1/0"),
                                                       ("in1 2/0", "in2 2/0")}
    assert (best["correlation"] > 0.99).all() and np.allclose(best["lag_ms"].abs(), 0.0, atol=0.07)
    assert len(run([x, y], between_only=False).df) == len(df) + 1 + 1     # + 1/0 × 1/1 in each input
    view = plot_of(t)
    assert view.corr.shape == (6, 6) and view.pairs[0][2] >= view.pairs[-1][2]
    # another sampling rate (15 kHz, half the samples over the same time): put on the first input's time grid
    t15 = (np.arange(45) - 15) / 15000.0 * 1000
    tpl = -100 * np.exp(-0.5 * (t15 / 0.15) ** 2) + 30 * np.exp(-0.5 * ((t15 - 0.4) / 0.25) ** 2)
    z = ClusterData(waveforms=np.tile(tpl, (40, 1)).astype(np.float32), spike_channel=np.ones(40, int),
                    peak_index=np.arange(40) * 300, pre=15, post=30, fs=15000.0, channels=[1],
                    labels=np.zeros(40, int), features=np.zeros((40, 0)), metrics=[])
    from nims.framework.core.warnings import collect
    with collect() as warned:
        zt = run([x, z])
    assert zt.df["correlation"].max() > 0.98
    assert any("sampling rates" in m for m in warned.messages)
    try:
        run([clusters({1: [narrow()]})])
        raise AssertionError("one unit cannot be compared")
    except ValueError as e:
        assert "fewer than two" in str(e)
