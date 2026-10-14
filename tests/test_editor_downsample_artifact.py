"""Data Editor: Downsample, Artifact rejection (automatic detection), and annotation-aware Re-reference."""
import time

import numpy as np
from scipy import signal

from nims.core import load_plugins
from nims.core.registry import PROCESSORS
from nims.core.warnings import collect
from nims.data import SignalData
from nims.data.annotations import annotate
from nims.processing.editor._artifact_detect import SCOPE_CHANNEL, merge_runs
from nims.processing.editor.downsample import DECIMATE, PICK, POLYPHASE, decimation_stages

load_plugins()


def run(name, x, **params):
    spec = PROCESSORS[name]
    return spec.run(spec.params_cls(**params), {"in": x})["out"]


def run_warn(name, x, **params):
    with collect() as w:
        y = run(name, x, **params)
    return y, w.messages


def noise(n_ch=4, seconds=2.0, fs=2000.0, seed=0, t0=0.0, sd=5.0):
    rng = np.random.default_rng(seed)
    data = rng.normal(0, sd, size=(n_ch, int(fs * seconds))).astype(np.float32)
    return SignalData(data=data, fs=fs, channels=list(range(1, n_ch + 1)), t0=t0)


# --- Downsample ------------------------------------------------------------------------------
def test_downsample_polyphase_factor_matches_scipy_and_keeps_annotations():
    x = annotate(noise(n_ch=3, seconds=1.0, fs=20000.0, t0=5.0), intervals=[[5.1, 5.2]], channels=[2])
    y, w = run_warn("Downsample", x, mode="Factor", factor=4, method=POLYPHASE)
    ref = signal.resample_poly(x.data.astype(np.float64), 1, 4, axis=-1)
    np.testing.assert_allclose(y.data, ref, atol=1e-4)
    assert y.data.dtype == np.float32 and y.fs == 5000.0 and y.t0 == 5.0 and w == []
    assert y.bad_intervals == [[5.1, 5.2]] and y.bad_channels == [2]
    assert y.history[-1]["op"] == "Downsample" and y.history[-1]["fs_out"] == 5000.0


def test_downsample_decimate_single_and_multi_stage():
    x = noise(n_ch=2, seconds=1.0, fs=20000.0)
    y = run("Downsample", x, factor=5, method=DECIMATE)
    ref = signal.decimate(x.data.astype(np.float64), 5, ftype="iir", zero_phase=True, axis=-1)
    np.testing.assert_allclose(y.data, ref, atol=1e-3)
    assert decimation_stages(20) == [10, 2] and decimation_stages(12) == [12] and decimation_stages(17) == [17]
    y = run("Downsample", x, factor=20, method=DECIMATE)
    ref = signal.decimate(signal.decimate(x.data.astype(np.float64), 10, zero_phase=True), 2, zero_phase=True)
    np.testing.assert_allclose(y.data, ref, atol=1e-3)
    assert y.fs == 1000.0 and y.n_samples == 1000


def test_downsample_pick_every_nth_and_anti_alias():
    fs = 2000.0
    t = np.arange(4000) / fs
    x = SignalData(data=np.sin(2 * np.pi * 900 * t)[None].astype(np.float32) * 100, fs=fs, channels=[1])
    picked = run("Downsample", x, factor=2, method=PICK)
    np.testing.assert_array_equal(picked.data, x.data[:, ::2])
    filtered = run("Downsample", x, factor=2, method=POLYPHASE)
    mid = slice(200, -200)                                  # away from edge effects
    assert np.abs(picked.data[:, mid]).max() > 50          # 900 Hz aliases to 100 Hz
    assert np.abs(filtered.data[:, mid]).max() < 5         # removed by the anti-alias filter


def test_downsample_target_rate_exact_rational_and_errors():
    x = noise(n_ch=2, seconds=0.5, fs=30000.0, t0=1.25)
    y, w = run_warn("Downsample", x, mode="Target rate", target_fs=7000.0)
    assert w == [] and y.fs == 7000.0 and y.t0 == 1.25
    np.testing.assert_allclose(y.data, signal.resample_poly(x.data.astype(np.float64), 7, 30, axis=-1), atol=1e-4)
    # integer ratio requested with decimate
    y, w = run_warn("Downsample", x, mode="Target rate", target_fs=3000.0, method=DECIMATE)
    assert w == [] and y.fs == 3000.0 and y.history[-1]["method_used"] == DECIMATE
    # non-integer ratio: decimate falls back to polyphase (warned)
    y, w = run_warn("Downsample", x, mode="Target rate", target_fs=7000.0, method=DECIMATE)
    assert y.history[-1]["method_used"] == POLYPHASE and any("polyphase" in m for m in w)
    # TDT-like rate: 1000 / 24414.0625 = 128 / 3125 exactly
    tdt = noise(n_ch=1, seconds=0.2, fs=24414.0625)
    y, w = run_warn("Downsample", tdt, mode="Target rate", target_fs=1000.0)
    assert (y.history[-1]["up"], y.history[-1]["down"]) == (128, 3125) and y.fs == 1000.0 and w == []
    # a ratio that needs approximation: warned, achieved fs recorded
    y, w = run_warn("Downsample", x, mode="Target rate", target_fs=1234.5678)
    assert any("achieved" in m for m in w) and abs(y.fs - 1234.5678) < 1.0
    assert y.fs == x.fs * y.history[-1]["up"] / y.history[-1]["down"]
    for bad in (dict(mode="Target rate", target_fs=40000.0), dict(mode="Factor", factor=0)):
        try:
            run("Downsample", x, **bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad}")


# --- Artifact rejection: automatic detection ---------------------------------------------------------------
FS = 2000.0


def artifact_signal(t0=0.0):
    """8 ch x 20 s of noise (sd 5 µV) with a spike (ch1), a step (ch2), a flat segment (ch3) and a
    dead channel (ch5)."""
    x = noise(n_ch=8, seconds=20.0, fs=FS, seed=3, t0=t0)
    d = x.data
    d[0, 6000:6005] += 500.0                  # spike at 3.0 s
    d[1, 16000:20000] += 150.0                # step up at 8.0 s, back down at 10.0 s
    d[2, 24000:26000] = 7.0                   # flat 12.0 .. 13.0 s
    d[4, :] = 0.0                             # dead channel
    return x


def near(a, b, tol=0.003):
    return abs(a - b) < tol


def test_artifact_detects_spike_step_flat_and_dead_channel():
    x = artifact_signal()
    y, w = run_warn("Artifact rejection", x, auto=True, amplitude=True, amp_k=8.0, jump=True, jump_k=10.0,
                    padding_ms=50.0, min_gap_ms=100.0)
    assert y.bad_channels == [5]
    assert y.data is x.data                                 # marks only, data untouched
    iv = y.bad_intervals
    # spike -> one padded interval around 3.0 s
    spike = [v for v in iv if v[0] < 3.0 < v[1]]
    assert len(spike) == 1 and near(spike[0][0], 2.95) and near(spike[0][1], 3.0025 + 0.05)
    # step 8..10 s: amplitude flags the raised part (150 µV > 8 x 5 µV), jumps flag both edges
    step = [v for v in iv if v[0] < 8.0 < v[1]]
    assert len(step) == 1 and near(step[0][0], 7.95) and near(step[0][1], 10.05)
    # flat segment 12..13 s on ch3 (window-aligned here) -> exactly padded
    assert [11.95, 13.05] in [[round(a, 4), round(b, 4)] for a, b in iv]
    assert len(iv) == 3
    rep = y.history[-1]["report"]
    assert y.history[-1]["op"] == "Artifact rejection" and rep["new_bad_channels"] == [5]
    assert rep["detections"]["flat"] > 0 and rep["detections"]["jump"] > 0 and rep["detections"]["amplitude"] > 0
    assert w == []
    rep_frac = rep["channel_marked_fraction"]
    assert rep_frac[5] == 1.0 and near(rep_frac[2], 2.1 / 20) and near(rep["marked_s"], 0.1025 + 2.1 + 1.1)
    # far too strict thresholds -> most of the recording marked -> warned
    _, w = run_warn("Artifact rejection", x, auto=True, amp_k=1.0, bad_channel_fraction=100.0)
    assert any("% of the recording" in m for m in w)


def test_artifact_flat_and_jump_alone():
    x = artifact_signal(t0=100.0)
    y = run("Artifact rejection", x, auto=True, amplitude=False, jump=False, flat=True, flat_window_ms=100.0,
            padding_ms=0.0, min_gap_ms=0.0)
    assert y.bad_channels == [5]
    assert len(y.bad_intervals) == 1 and near(y.bad_intervals[0][0], 112.0) and near(y.bad_intervals[0][1], 113.0)
    y = run("Artifact rejection", x, auto=True, amplitude=False, jump=True, flat=False, padding_ms=10.0, min_gap_ms=0.0)
    # jumps: spike onset/offset (merged within padding) and both step edges; dead ch5 has no jumps
    starts = [a - 100.0 for a, _ in y.bad_intervals]
    assert len(starts) == 3 and all(near(s, e - 0.0005 - 0.01) for s, e in zip(starts, [3.0, 8.0, 10.0]))
    assert y.bad_channels == []


def test_artifact_padding_and_merge_gap():
    x = noise(n_ch=2, seconds=5.0, fs=FS, seed=4)
    x.data[0, 2000] += 400.0          # 1.00 s
    x.data[1, 2300] += 400.0          # 1.15 s (other channel)
    kw = dict(jump=False, flat=False, padding_ms=50.0)
    merged = run("Artifact rejection", x, auto=True, min_gap_ms=100.0, **kw).bad_intervals
    assert len(merged) == 1 and near(merged[0][0], 0.95) and near(merged[0][1], 1.2005)
    split = run("Artifact rejection", x, auto=True, min_gap_ms=0.0, **kw).bad_intervals
    assert len(split) == 2 and near(split[0][1], 1.0505) and near(split[1][0], 1.10)
    none = run("Artifact rejection", x, auto=True, min_gap_ms=0.0, padding_ms=0.0, jump=False, flat=False,
               amp_k=0.0, amp_abs_uv=1000.0)
    assert none.bad_intervals == [] and none.history[-1]["report"]["intervals"] == 0
    absolute = run("Artifact rejection", x, auto=True, amp_k=0.0, amp_abs_uv=300.0, min_gap_ms=0.0, **kw)
    assert len(absolute.bad_intervals) == 2


def test_artifact_replace_vs_add_and_existing_bad_channels():
    x = artifact_signal()
    x.data[6, 30000:30004] += 800.0   # spike on ch7 at 15 s, but ch7 is already marked bad
    x = annotate(x, intervals=[[0.5, 0.6]], channels=[7])
    kw = dict(jump=False, flat=False, padding_ms=0.0, min_gap_ms=0.0, channels="1, 7")
    added = run("Artifact rejection", x, auto=True, **kw)
    assert added.bad_channels == [7] and [0.5, 0.6] in added.bad_intervals
    assert len(added.bad_intervals) == 2 and not any(v[0] <= 15.0 <= v[1] for v in added.bad_intervals)
    replaced = run("Artifact rejection", x, auto=True, mode="replace", **kw)
    assert [0.5, 0.6] not in replaced.bad_intervals and replaced.bad_channels == []
    assert any(v[0] <= 15.0 <= v[1] for v in replaced.bad_intervals)   # ch7 checked again
    # per-channel scope: only bad channels; fraction 0 -> any detection marks the channel
    per = run("Artifact rejection", artifact_signal(), auto=True, scope=SCOPE_CHANNEL, bad_channel_fraction=0.0)
    assert per.bad_intervals == [] and sorted(per.bad_channels) == [1, 2, 3, 5]
    per = run("Artifact rejection", artifact_signal(), auto=True, scope=SCOPE_CHANNEL, bad_channel_fraction=8.0)
    assert per.bad_channels == [2, 5]  # step on ch2 covers 10.5 % of the time, flat ch3 5.5 %
    per = run("Artifact rejection", x, auto=True, scope=SCOPE_CHANNEL, bad_channel_fraction=8.0,
              mode="replace", channels="1-6")
    assert per.bad_intervals == [] and per.bad_channels == [2, 5]   # replace: upstream marks dropped
    # any-channel scope with a fraction: ch2 becomes a bad channel, its step is no interval
    y = run("Artifact rejection", artifact_signal(), auto=True, bad_channel_fraction=8.0)
    assert y.bad_channels == [2, 5] and not any(v[0] < 9.0 < v[1] for v in y.bad_intervals)


def test_merge_runs_vectorized():
    s, e = merge_runs(np.array([10, 0, 30, 12]), np.array([15, 5, 40, 20]), gap=0)
    assert s.tolist() == [0, 10, 30] and e.tolist() == [5, 20, 40]
    s, e = merge_runs(np.array([0, 10, 30]), np.array([5, 20, 40]), gap=5)
    assert s.tolist() == [0, 30] and e.tolist() == [20, 40]


def test_artifact_timing_large_array():
    """Not a strict limit: prints the time for 32 ch x 20 s x 20 kHz (32 ch x 5 min took ~2.6 s)."""
    rng = np.random.default_rng(0)
    fs, n_ch, sec = 20000.0, 32, 20.0
    data = rng.standard_normal((n_ch, int(fs * sec)), dtype=np.float32) * 5
    data[3, 100000:100010] += 500
    data[7, :] = 0
    x = SignalData(data=data, fs=fs, channels=list(range(n_ch)))
    t = time.perf_counter()
    y = run("Artifact rejection", x, auto=True)
    dt = time.perf_counter() - t
    print(f"    artifact_auto: {n_ch} ch x {sec:g} s x {fs:g} Hz in {dt:.2f} s "
          f"({data.size / dt / 1e6:.0f} Msamples/s incl. fixed statistics cost)")
    assert y.bad_channels == [7] and any(v[0] <= 5.0 <= v[1] for v in y.bad_intervals)
    t = time.perf_counter()
    run("Downsample", x, factor=20)
    print(f"    downsample x20 polyphase: {time.perf_counter() - t:.2f} s")


# --- Re-reference respects bad channels --------------------------------------------------------
def test_rereference_excludes_bad_channels():
    x = noise(n_ch=5, seconds=0.5, fs=FS, seed=5)
    x.data[2] += 1000.0                                    # a broken channel would dominate the CAR
    d = x.data.astype(np.float64)
    marked = annotate(x, channels=[3])
    car = run("Re-reference", marked)
    np.testing.assert_allclose(car.data, d - d[[0, 1, 3, 4]].mean(axis=0, keepdims=True), atol=1e-3)
    assert car.bad_channels == [3] and car.history[-1]["excluded_bad_channels"] == [3]
    np.testing.assert_allclose(car.data, run("Re-reference", x, exclude="3").data, atol=1e-4)
    cmr = run("Re-reference", marked, method="CMR (median)", exclude="1")
    np.testing.assert_allclose(cmr.data, d - np.median(d[[1, 3, 4]], axis=0, keepdims=True), atol=1e-3)
    # without marks: unchanged behaviour, no extra history key
    plain = run("Re-reference", x)
    np.testing.assert_allclose(plain.data, d - d.mean(axis=0, keepdims=True), atol=1e-3)
    assert "excluded_bad_channels" not in plain.history[-1]
    try:
        run("Re-reference", annotate(x, channels=[1, 2, 3]), exclude="4, 5")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError when every channel is excluded")
