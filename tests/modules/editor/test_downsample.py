"""Downsample block: polyphase / decimate / every n-th sample, target rates, annotations kept."""
import numpy as np
from scipy import signal

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.warnings import collect
from nims.framework.datatype import SignalData
from nims.framework.datatype.annotations import annotate
from nims.modules.editor.downsample import DECIMATE, PICK, POLYPHASE, decimation_stages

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
    np.testing.assert_allclose(y.data[:, 20:-20], ref[:, 20:-20], atol=1e-4)    # the ends: continued, see below
    assert y.data.dtype == np.float32 and y.fs == 5000.0 and y.t0 == 5.0 and w == []
    assert y.bad_intervals == [[5.1, 5.2]] and y.bad_channels == [2]
    assert y.history[-1]["op"] == "Downsample" and y.history[-1]["fs_out"] == 5000.0


def test_downsample_ends_keep_an_offset_and_a_trend():
    """A DC offset or a slow trend goes on to the ends (no droop toward zero), as with Resample."""
    fs, n = 20000.0, 20000
    t = np.arange(n) / fs
    x = SignalData(data=np.vstack([np.full(n, 500.0), 100.0 + 50.0 * t]).astype(np.float32), fs=fs, channels=[1, 2])
    for params in (dict(mode="Factor", factor=4, method=POLYPHASE), dict(mode="Target rate", target_fs=441.0)):
        y = run("Downsample", x, **params)
        ty = np.arange(y.n_samples) / y.fs
        np.testing.assert_allclose(y.data[0], 500.0, rtol=1e-4, err_msg=str(params))
        np.testing.assert_allclose(y.data[1], 100.0 + 50.0 * ty, atol=0.05, err_msg=str(params))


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
    ref = signal.resample_poly(x.data.astype(np.float64), 7, 30, axis=-1)
    np.testing.assert_allclose(y.data[:, 12:-12], ref[:, 12:-12], atol=1e-4)            # the ends: continued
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


# --- a recording still in its file (large recordings) -------------------------------------------------------
def test_downsample_of_a_recording_in_its_file_equals_downsampling_it_in_memory():
    from tests.helpers.in_file import in_file
    x = noise(n_ch=3, seconds=3.0, fs=20000.0, seed=3)
    for params in [dict(mode="Factor", factor=7, method=POLYPHASE), dict(mode="Target rate", target_fs=441.0),
                   dict(mode="Factor", factor=5, method=PICK), dict(mode="Factor", factor=10, method=DECIMATE)]:
        whole = run("Downsample", x, **params)
        with in_file(x, piece_bytes=3 * 4 * 5000) as y:      # 5000-sample pieces: 12 of them
            pieces = run("Downsample", y, **params)
        assert isinstance(pieces.data, np.ndarray) and pieces.fs == whole.fs
        np.testing.assert_array_equal(pieces.data, whole.data, err_msg=str(params))


def test_iir_decimation_keeps_the_samples_around_a_nan():
    """One NaN in a channel: Decimate filters the clean stretches on their own (the rest of the channel stays)."""
    rng = np.random.default_rng(7)
    d = rng.normal(size=(2, 1000)).astype(np.float32)
    d[0, 500] = np.nan
    y = run("Downsample", SignalData(data=d, fs=1000.0, channels=[1, 2]), factor=2, method=DECIMATE)
    assert np.isnan(y.data[0]).sum() <= 2 and not np.isnan(y.data[1]).any()
    clean = run("Downsample", SignalData(data=d[1:], fs=1000.0, channels=[2]), factor=2, method=DECIMATE)
    assert np.array_equal(y.data[1], clean.data[0])   # a channel without NaN: exactly as before


def test_iir_decimation_in_stages_leaves_too_short_stretches_nan():
    """Factor 20 / 40 (two stages): a stretch long enough for the first stage but not the next stays NaN."""
    for factor, at in ((20, 100), (20, 270), (40, 200)):
        d = np.random.default_rng(9).normal(size=(1, 4000)).astype(np.float32)
        d[0, at] = np.nan
        y = run("Downsample", SignalData(data=d, fs=4000.0, channels=[1]), factor=factor, method=DECIMATE)
        assert y.data.shape[1] == 4000 // factor and np.isnan(y.data).sum() < 4000 // factor // 2, (factor, at)
