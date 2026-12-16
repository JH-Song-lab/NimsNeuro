"""Samples that are not numbers (NaN / inf) count like bad intervals (nims/framework/datatype/annotations.py):
good_mask / good_segments leave them out, per channel when asked, once per data array; the blocks that measure
over clean stretches then give the same result as with those samples marked as a bad interval."""
import dataclasses

import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core.params import from_dict
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.warnings import collect
from nims.framework.datatype import EpochedData, SignalData
from nims.framework.datatype import annotations as ann
from nims.framework.datatype.annotations import annotate, good_mask, good_segments, nonfinite_samples
from nims.framework.datatype.lazy import ComputedArray

from helpers.in_file import in_file

load_plugins()
FS = 1000.0


def signal(seconds=10.0, seed=0):
    """Two channels sharing a 10 Hz rhythm (so connectivity is not zero), a 200 Hz burst at 7 s, and noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * FS)) / FS
    common = np.sin(2 * np.pi * 10 * t) + 3 * np.exp(-((t - 7.0) / 0.03) ** 2) * np.sin(2 * np.pi * 200 * t)
    data = np.vstack([common + 0.3 * rng.normal(size=len(t)), np.roll(common, 5) + 0.3 * rng.normal(size=len(t))])
    return SignalData(data=data.astype(np.float32), fs=FS, channels=[1, 2])


def holed(x, a=5000, b=5500, row=0, value=np.nan):
    d = np.array(x.data, copy=True)
    d[row, a:b] = value
    return x.derive(d)


def test_masks_leave_out_samples_that_are_not_numbers():
    x = signal()
    assert nonfinite_samples(x) is None and good_segments(x) == [(0, x.n_samples)]
    h = holed(x, value=np.inf)
    with collect() as warned:
        assert good_segments(h) == [(0, 5000), (5500, 10000)]
        good_segments(h)
    assert warned.messages == [ann.NOT_NUMBERS]                          # once per block run
    assert good_segments(h, rows=[1]) == [(0, 10000)]                     # only channel 2: all numbers
    assert good_segments(h, rows=()) == [(0, 10000)]                      # a block that handles them itself
    np.testing.assert_array_equal(good_mask(h), good_mask(annotate(x, intervals=[[5.0, 5.5]])))
    assert nonfinite_samples(h) is nonfinite_samples(h)                   # found once, then kept
    with in_file(h) as f:                                                 # data still in its file: read for it
        assert good_segments(f) == [(0, 5000), (5500, 10000)]
        computed = dataclasses.replace(f, data=ComputedArray(f.data, lambda s, rows, a, b: s.read(rows, a, b),
                                                             f.data.shape))
        assert nonfinite_samples(computed) is not None                    # its source has them: looked at
    with in_file(x) as f:
        computed = dataclasses.replace(f, data=ComputedArray(f.data, lambda s, rows, a, b: s.read(rows, a, b) * 2,
                                                             f.data.shape))
        assert nonfinite_samples(computed) is None                        # its source has none: not computed


def run(name, x, port="in", **params):
    spec = PROCESSORS[name]
    out = spec.run(from_dict(spec.params_cls, params), {port: x})
    return next(v for v in out.values() if hasattr(v, "df")).df      # the result table


def numbers(df):
    return df.select_dtypes("number").to_numpy(float)


def test_blocks_give_the_bad_interval_result_for_samples_that_are_not_numbers():
    x = signal()
    gap = annotate(x, intervals=[[5.0, 5.5]])
    for name, params in (("Coherence", {}), ("Cross-correlation", {}), ("Phase locking (PLV)", {}),
                         ("Oscillation events", {"band_lo": 150.0, "band_hi": 250.0}),
                         ("Spectral analysis", {}), ("Granger causality", {"order_mode": "Fixed", "order": 5})):
        with collect() as warned:
            got = run(name, holed(x), **params)
        want = run(name, gap, **params)
        assert ann.NOT_NUMBERS in warned.messages, name
        assert np.isfinite(numbers(want)).sum() == np.isfinite(numbers(got)).sum(), name
        np.testing.assert_allclose(numbers(got), numbers(want), rtol=1e-6, atol=1e-12, err_msg=name)


def test_measure_leaves_waves_with_not_numbers_empty():
    t = np.arange(-0.2, 0.6, 1 / FS)
    wave = 5 * np.exp(-((t - 0.1) / 0.02) ** 2)
    data = np.tile(wave, (3, 2, 1)).astype(np.float32)
    data[1, 0, 300] = np.nan                                              # epoch 2, channel 1, inside the window
    data[2, 1, 250] = np.inf                                              # epoch 3, channel 2: inf too
    e = EpochedData(data=data, fs=FS, channels=[1, 2], t_pre=0.2, epoch_onsets=np.array([1.0, 3.0, 5.0]),
                    epoch_labels=["a", "a", "a"], bad_channels=[])
    spec = PROCESSORS["Measure"]
    with collect() as warned:
        df = spec.run(from_dict(spec.params_cls, {"start": 0.0, "end": 0.3}), {"epochs": e, "signal": None})["out"].df
    hit = ((df.channel == 1) & (df.epoch == 2)) | ((df.channel == 2) & (df.epoch == 3))
    assert df[hit].select_dtypes("number").drop(columns=["channel", "epoch", "onset_s"]).isna().all().all()
    assert np.allclose(df[~hit]["peak_latency_s"], 0.1) and any("not numbers" in m for m in warned.messages)


def test_channels_marked_bad_do_not_count():
    """A channel already marked bad (e.g. dead, all NaN) is left out anyway: it must not take the others' samples."""
    from nims.modlib.internal.preprocess.shared import clean_samples
    x = signal()
    d = np.vstack([x.data, np.full((1, x.n_samples), np.nan, np.float32)])
    y = SignalData(data=d, fs=FS, channels=[1, 2, 3], bad_channels=[3])
    assert good_segments(y) == [(0, y.n_samples)] and len(clean_samples(y, 10 ** 9)) == y.n_samples
    assert good_segments(y, rows=[2]) == []                       # asked for explicitly: it counts
    spec = PROCESSORS["Whitening"]
    out = spec.run(from_dict(spec.params_cls, {}), {"in": y})["out"]
    assert np.isfinite(np.asarray(out.data)[:2]).all()


def test_blocks_that_handle_not_numbers_themselves():
    """Spike Detection: one NaN no longer silences its channel (noise σ without it), no snippet holds NaN / inf.
    Line noise removal: NaN / inf stay where they are, nowhere else, in every method. Artifact rejection: its automatic
    detection still works in replace mode."""
    from helpers.spike import spiky_signal
    x = spiky_signal(seed=21)
    h = np.array(x.data, copy=True)
    h[0, 1502] = np.nan
    h[1, 5000] = -np.inf
    det = PROCESSORS["Spike Detection"]
    for params in ({"mode": "Both"}, {"method": "µV", "mode": "Both", "high": 40.0, "low": -40.0}):
        clean = det.run(from_dict(det.params_cls, params), {"in": x})["spikes"]
        with collect() as warned:
            got = det.run(from_dict(det.params_cls, params), {"in": x.derive(h)})["spikes"]
        assert got.counts()[1] >= clean.counts()[1] - 1 and np.isfinite(got.waveforms).all(), params
        assert any("not numbers" in m for m in warned.messages), (params, warned.messages)
        np.testing.assert_array_equal(got.peak_index[got.spike_channel == 3], clean.peak_index[clean.spike_channel == 3])

    t = np.arange(10000) / FS
    d = np.vstack([np.sin(2 * np.pi * 60 * t) + np.random.default_rng(i).normal(0, 0.2, len(t)) for i in range(3)])
    sig = SignalData(data=d.astype(np.float32), fs=FS, channels=[1, 2, 3])
    hd = np.array(sig.data, copy=True)
    hd[0, 3000:3050] = np.nan
    spec = PROCESSORS["Line noise removal"]
    for method in ("Sinusoid regression (sliding window)", "Notch filter bank (zero phase)", "Notch filter bank (causal)"):
        p = from_dict(spec.params_cls, {"method": method})
        out = np.asarray(spec.run(p, {"in": sig.derive(hd)})["out"].data)
        assert np.array_equal(np.flatnonzero(~np.isfinite(out[0])), np.arange(3000, 3050)), method
        if method != "Sinusoid regression (sliding window)":            # filtered channel by channel
            np.testing.assert_array_equal(out[1:], np.asarray(spec.run(p, {"in": sig})["out"].data)[1:])

    art = PROCESSORS["Artifact rejection"]
    a = np.array(sig.data, copy=True)
    a[0, 7000] = 30.0
    a[0, 2000] = np.nan
    marks = [art.run(from_dict(art.params_cls, {"auto": True, "mode": mode}), {"in": sig.derive(a)})["out"].bad_intervals
             for mode in ("add", "replace")]
    assert marks[0] == marks[1] and len(marks[1]) == 1 and marks[1][0][0] < 7.0 < marks[1][0][1]


def test_line_noise_regression_with_a_channel_of_not_numbers():
    """A channel marked bad and all NaN must not stop the fit of the others (the 60 Hz hum still goes)."""
    t = np.arange(10000) / FS
    d = np.vstack([np.sin(2 * np.pi * 60 * t) + np.random.default_rng(i).normal(0, 0.2, len(t)) for i in range(4)])
    d[3] = np.nan
    x = SignalData(data=d.astype(np.float32), fs=FS, channels=[1, 2, 3, 4], bad_channels=[4])
    spec = PROCESSORS["Line noise removal"]
    out = np.asarray(spec.run(from_dict(spec.params_cls, {}), {"in": x})["out"].data)
    hum = lambda v: np.abs(np.fft.rfft(v))[600]                       # noqa: E731  (60 Hz bin of 10 s)
    assert all(hum(out[i]) < 0.01 * hum(d[i]) for i in range(3)) and np.isnan(out[3]).all()
