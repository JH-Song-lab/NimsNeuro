"""Burst detection block: max interval and Poisson surprise on spike trains with known bursts; table, events, window."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402

from nims.modlib.internal.spike.bursts import max_interval_bursts, poisson_surprise_bursts, surprise  # noqa: E402
from nims.framework.core import load_plugins  # noqa: E402
from nims.framework.core.params import from_dict  # noqa: E402
from nims.framework.core.registry import PROCESSORS  # noqa: E402
from nims.framework.datatype import SpikeData  # noqa: E402
from nims.framework.datatype.annotations import annotate  # noqa: E402
from nims.framework.core.block_plot import plot_of  # noqa: E402

load_plugins()
FS = 20000.0
NAME = "Burst detection"
SECONDS = 120.0


def train(seed=0, every=5.0, n_in=5, isi_ms=4.0, rate=1.0):
    """Sparse random spikes (≥ 200 ms apart) plus a burst of n_in spikes every `every` s (first at every / 2)."""
    rng = np.random.default_rng(seed)
    bg = np.cumsum(0.2 + rng.exponential(1 / rate, int(SECONDS * rate * 2)))
    bg = bg[bg < SECONDS]
    starts = np.arange(every / 2, SECONDS - 1, every)
    bursts = (starts[:, None] + np.arange(n_in) * isi_ms / 1000).ravel()
    bg = bg[np.min(np.abs(bg[:, None] - starts[None, :]), axis=1) > 0.15]   # keep the background away from bursts
    return np.sort(np.concatenate([bg, bursts])), starts


def spikes(times_by_channel: dict):
    ch = np.concatenate([[c] * len(t) for c, t in times_by_channel.items()])
    t = np.concatenate(list(times_by_channel.values()))
    order = np.argsort(t)
    n = len(t)
    return SpikeData(waveforms=np.zeros((n, 10), np.float32), spike_channel=ch[order],
                     peak_index=np.round(t[order] * FS).astype(np.int64), pre=4, post=6, fs=FS,
                     channels=sorted(times_by_channel), detection={"duration_s": SECONDS})


def run(x, **params):
    spec = PROCESSORS[NAME]
    return spec.run(from_dict(spec.params_cls, params), {"spikes": x})


def test_both_methods_find_the_known_bursts():
    t, starts = train()
    mi = max_interval_bursts(t, 0.01, 0.02, 0.05, 0.0, 3)
    assert len(mi) == len(starts)
    assert np.allclose([t[a] for a, _, _ in mi], starts, atol=1e-9) and all(b - a + 1 == 5 for a, b, _ in mi)
    ps = poisson_surprise_bursts(t, 3.0, 3)
    assert len(ps) == len(starts) and all(s >= 3 for *_, s in ps)
    assert np.allclose([t[a] for a, _, _ in ps], starts, atol=1e-9)
    # a random train has (almost) no surprising bursts; surprise grows with spikes in a short time
    rng = np.random.default_rng(1)
    rand = np.sort(rng.uniform(0, SECONDS, 240))
    assert len(poisson_surprise_bursts(rand, 5.0, 3)) <= 1
    assert surprise(6, 0.02, 2.0) > surprise(3, 0.02, 2.0) > 0
    assert max_interval_bursts(np.array([0.0]), 0.01, 0.02, 0.05, 0.0, 3) == []


def test_block_table_events_and_artifacts():
    t1, starts = train(seed=0)
    t2, _ = train(seed=2, every=10.0)
    x = spikes({1: t1, 2: t2})
    out = run(x)
    df = out["table"].df
    assert list(df["unit"]) == ["1", "2"] and list(df["bursts"]) == [len(starts), len(np.arange(5, SECONDS - 1, 10))]
    assert abs(df["bursts_per_min"].iloc[0] - len(starts) / 2.0) < 1e-9
    assert np.allclose(df["mean_spikes"], 5) and np.allclose(df["mean_duration_ms"], 16.0, atol=0.1)
    ev = out["events"]
    assert ev.n_events == int(df["bursts"].sum()) and set(ev.labels) == {"burst 1", "burst 2"}
    assert np.allclose(ev.durations, 0.016, atol=1e-4)
    per = run(x, rows="per burst", method="Poisson surprise")["table"].df
    assert {"burst", "start_s", "end_s", "intra_rate_hz", "surprise"} <= set(per.columns)
    assert (per["surprise"] >= 3).all()
    assert "surprise" not in run(x, rows="per burst")["table"].df.columns
    # a burst inside a bad interval is left out (and kept when artifacts are allowed)
    bad = annotate(x, intervals=[[starts[0] - 0.01, starts[0] + 0.1]])
    assert run(bad)["table"].df["bursts"].iloc[0] == len(starts) - 1
    assert run(bad, reject_bad=False)["table"].df["bursts"].iloc[0] == len(starts)
    try:
        run(x, max_start_ms=30.0, max_end_ms=20.0)
        raise AssertionError("an end limit below the start limit must be refused")
    except ValueError as e:
        assert "End" in str(e)
    view = plot_of(out["table"])
    assert view.units == ["1", "2"] and len(view.bursts[0]) == len(starts) and view.in_burst[0].sum() == 5 * len(starts)


def test_a_burst_overlaps_a_bad_interval_only_when_they_share_time():
    from nims.modules.processor.spike.burst_detection import _overlaps
    bad = [(2.0, 3.0)]
    assert not _overlaps(1.0, 2.0, bad) and not _overlaps(3.0, 4.0, bad)       # they only touch
    assert _overlaps(1.0, 2.5, bad) and _overlaps(2.5, 4.0, bad) and _overlaps(2.2, 2.4, bad) and _overlaps(1, 4, bad)
