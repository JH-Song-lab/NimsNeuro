"""Template realign block: jittered / peak-biased spike times are pulled onto the units' templates; labels stay;
doubles go; the signal must be the detection's; the window."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402

from nims.modlib.internal.spike.curation import channel_signature  # noqa: E402
from nims.modlib.internal.spike.template_realign import PEAK, TROUGH, reference_offset  # noqa: E402
from nims.framework.core import load_plugins  # noqa: E402
from nims.framework.core.params import from_dict  # noqa: E402
from nims.framework.core.registry import PROCESSORS  # noqa: E402
from nims.framework.datatype import ClusterData, SignalData  # noqa: E402
from nims.framework.core.block_plot import plot_of  # noqa: E402

from helpers.spike import close  # noqa: E402

load_plugins()
FS, PRE, POST = 30000.0, 30, 45
NAME = "Template realign"
T = (np.arange(-30, 46)) / FS * 1000


def unit_shape(kind):
    if kind == 0:     # a narrow negative spike
        return -120 * np.exp(-0.5 * (T / 0.12) ** 2) + 35 * np.exp(-0.5 * ((T - 0.35) / 0.2) ** 2)
    return -70 * np.exp(-0.5 * ((T + 0.1) / 0.25) ** 2) + 60 * np.exp(-0.5 * ((T - 0.45) / 0.25) ** 2)   # wide


def recording(n_per_unit=300, jitter=6, noise=6.0, seed=0):
    """One channel with two units at known times; detection points off by up to ± jitter samples."""
    rng = np.random.default_rng(seed)
    n = int(60 * FS)
    row = rng.normal(0, noise, n)
    true, labels = [], []
    times = np.sort(rng.choice(np.arange(200, n - 200, 120), 2 * n_per_unit, replace=False))
    for k, t in enumerate(times):
        u = k % 2
        row[t - 30:t + 46] += unit_shape(u)
        true.append(t)
        labels.append(u)
    true, labels = np.array(true), np.array(labels)
    peaks = true + rng.integers(-jitter, jitter + 1, len(true))
    sig = SignalData(data=row[None, :].astype(np.float32), fs=FS, channels=[1])
    waves = row[peaks[:, None] + np.arange(-PRE, POST)[None, :]].astype(np.float32)
    c = ClusterData(waveforms=waves, spike_channel=np.ones(len(peaks), int), peak_index=peaks, pre=PRE, post=POST,
                    fs=FS, channels=[1], labels=labels, features=np.zeros((len(peaks), 2)),
                    metrics=[{"channel": 1, "label": u, "n": int((labels == u).sum())} for u in (0, 1)],
                    detection={"duration_s": 60.0})
    return sig, c, true


def run(c, sig, **params):
    spec = PROCESSORS[NAME]
    return spec.run(from_dict(spec.params_cls, params), {"clusters": c, "signal": sig})


def test_jittered_spikes_line_up_on_their_template():
    sig, c, true = recording()
    out = run(c, sig)
    new = out["clusters"]
    assert new.n_spikes == c.n_spikes
    for u in (0, 1):
        m = c.labels == u
        before = np.std(c.peak_index[m] - true[m])
        after = np.std(new.peak_index[new.labels == u] - true[m])
        assert before > 3 and after < 0.8, (u, before, after)      # ± 6 samples of jitter → under one sample
    # unit 0: its template's trough is the reference, so the spikes sit on the true trough (time 0 of the shape)
    assert abs(np.median(new.peak_index[new.labels == 0] - true[c.labels == 0])) <= 1
    df = out["table"].df
    assert list(df["unit"]) == ["1/0", "1/1"] and (df["corr_after"] > df["corr_before"]).all()
    assert (df["moved_pct"] > 50).all() and (df["max_abs_shift_ms"] <= 0.5 + 1e-9).all()
    m0 = [m for m in new.metrics if m["label"] == 0][0]
    assert {"p2p", "iso", "snr", "presence", "d_prime", "group"} <= set(m0)
    view = plot_of(out["table"])
    assert view.units == ["1/0", "1/1"] and view.before[0].shape == view.after[0].shape
    # a reference point of the template (trough / peak / larger)
    shape = unit_shape(1)
    assert reference_offset(shape, PRE, TROUGH) == int(np.argmin(shape)) - PRE
    assert reference_offset(shape, PRE, PEAK) == int(np.argmax(shape)) - PRE


def test_peak_alignment_bias_is_removed():
    """Aligned on the noisy minimum sample, the mean trough is too deep; realigned, it is close to the true one."""
    sig, c, true = recording(jitter=0, noise=12.0, seed=3)
    row = sig.data[0].astype(float)
    m = c.labels == 0
    # what a peak detector does: the minimum sample within ± 0.2 ms of the spike
    win = np.arange(-6, 7)
    picked = true[m] + win[np.argmin(row[true[m][:, None] + win[None, :]], axis=1)]
    biased = row[picked[:, None] + np.arange(-PRE, POST)[None, :]].mean(axis=0)
    real = unit_shape(0).min()
    peaks = c.peak_index.copy()
    peaks[m] = picked
    c2 = ClusterData(waveforms=row[peaks[:, None] + np.arange(-PRE, POST)[None, :]].astype(np.float32),
                     spike_channel=c.spike_channel, peak_index=peaks, pre=PRE, post=POST, fs=FS, channels=[1],
                     labels=c.labels, features=c.features, metrics=[], detection=c.detection)
    new = run(c2, sig)["clusters"]
    after = new.waveforms[new.labels == 0].mean(axis=0)
    assert biased.min() < real - 5                              # the bias: deeper than the real trough
    assert abs(after.min() - real) < abs(biased.min() - real) / 2


def test_labels_stay_doubles_go_and_the_signal_must_match():
    sig, c, true = recording(n_per_unit=100)
    spec = PROCESSORS["Spike Curation"]
    cur = spec.run(from_dict(spec.params_cls, {"groups": {"1": {"0": "good", "1": "mua"}},
                                                "based_on": {"1": channel_signature(c, 1)}}), {"clusters": c})["clusters"]
    out = run(cur, sig)["clusters"]
    assert out.group_of(1, 0) == "good" and out.group_of(1, 1) == "mua"
    # the same spike detected twice (2 samples apart): after realigning both land on it, one is removed
    i = int(np.flatnonzero(c.labels == 0)[5])
    peaks = np.append(c.peak_index, c.peak_index[i] + 2)
    row = sig.data[0]
    dup = ClusterData(waveforms=row[peaks[:, None] + np.arange(-PRE, POST)[None, :]].astype(np.float32),
                      spike_channel=np.ones(len(peaks), int), peak_index=peaks, pre=PRE, post=POST, fs=FS,
                      channels=[1], labels=np.append(c.labels, 0), features=np.zeros((len(peaks), 2)), metrics=[],
                      detection=c.detection)
    res = run(dup, sig)
    assert res["clusters"].n_spikes == c.n_spikes and res["table"].df["doubles_removed"].sum() == 1
    other = SignalData(data=(sig.data * 0.5).astype(np.float32), fs=FS, channels=[1])
    try:
        run(c, other)
        raise AssertionError("another signal must be refused")
    except ValueError as e:
        assert "Spike Detection got" in str(e)
