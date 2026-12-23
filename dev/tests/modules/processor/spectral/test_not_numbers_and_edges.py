"""Spectral / time-frequency blocks with samples that are not numbers and at their edges (bug sweep, area 3):
spectrograms of the chosen channels, oscillation events not joined across a bad interval, PAC's main pair not
changed by the comodulogram, Granger band rows at high sampling rates, epoch time-frequency / Hilbert / Envelope
around NaN, a PSD segment shorter than two samples."""
import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.warnings import collect
from nims.framework.datatype import EpochedData, SignalData

load_plugins()


def run(name, inputs, **kw):
    spec = PROCESSORS[name]
    with collect():
        return spec.run(spec.params_cls(**kw), inputs)


def test_a_spectrogram_of_one_channel_ignores_nan_in_another():
    t = np.arange(10000) / 1000.0
    ch2 = 6.0 * np.sin(2 * np.pi * 40.0 * t)
    ch2[4000:5000] = np.nan
    x = SignalData(data=np.vstack([10.0 * np.sin(2 * np.pi * 10.0 * t), ch2]).astype(np.float32), fs=1000.0,
                   channels=[1, 2])
    for method in ("STFT", "Multitaper"):
        sg = run("Spectral analysis", {"in": x}, sg_channels="Shown channel", channel="1", spec_method=method)
        assert not np.isnan(sg["spectrogram"].sxx[0]).any(), method


def test_oscillation_events_are_not_joined_across_a_bad_interval():
    fs, n = 1000.0, 5000
    t = np.arange(n) / fs
    rng = np.random.default_rng(0)
    env = np.exp(-0.5 * ((t - 1.93) / 0.015) ** 2) + np.exp(-0.5 * ((t - 2.11) / 0.015) ** 2)
    x = (rng.standard_normal(n) + 20.0 * env * np.sin(2 * np.pi * 200.0 * t)).astype(np.float32)
    sig = SignalData(data=x[None], fs=fs, t0=10.0, channels=[1], bad_intervals=[(12.00, 12.04)])
    df = run("Oscillation events", {"in": sig}, band_lo=150.0, band_hi=250.0, gap_ms=150.0)["table"].df
    assert len(df) == 2 and np.allclose(df["frequency_hz"], 200.0, atol=5.0)


def test_pac_main_pair_is_the_same_with_the_comodulogram_on():
    fs = 1000.0
    rng = np.random.default_rng(1)
    t = np.arange(int(10 * fs)) / fs
    th = np.sin(2 * np.pi * 6 * t)
    x = SignalData(data=(10 * th + 3 * (1 + 0.8 * th) * np.sin(2 * np.pi * 60 * t) + rng.normal(size=len(t)) * 0.3
                         )[None].astype(np.float32), fs=fs, channels=[1])
    kw = dict(phase_lo=4.0, phase_hi=8.0, amp_lo=45.0, amp_hi=75.0)
    off = run("Phase-amplitude coupling", {"in": x}, **kw)["table"].df
    on = run("Phase-amplitude coupling", {"in": x}, comodulogram=True, **kw)["table"].df
    assert off["mi"].iloc[0] == on["mi"].iloc[0]
    short = SignalData(data=x.data[:, :5000], fs=fs, channels=[1])             # too short for the 1 Hz cells
    assert run("Phase-amplitude coupling", {"in": short}, comodulogram=True, **kw)["table"].df["mi"].iloc[0] > 0


def test_granger_band_rows_at_high_sampling_rates():
    rng = np.random.default_rng(2)
    for fs in (1000.0, 20000.0):
        a = rng.normal(size=20000)
        b = np.zeros(20000)
        for i in range(2, 20000):
            b[i] = 0.5 * b[i - 1] + 0.8 * a[i - 2] + 0.3 * rng.normal()
        x = SignalData(data=np.vstack([a, b]).astype(np.float32), fs=fs, channels=[1, 2])
        df = run("Granger causality", {"in": x}, order_mode="Fixed", order=5, rows="per direction × band")["table"].df
        assert df["spectral_gc"].notna().all(), fs


def test_one_nan_sample_does_not_wipe_out_the_rest():
    rng = np.random.default_rng(3)
    t = np.arange(2000) / 1000.0
    row = (np.sin(2 * np.pi * 10 * t) + 0.1 * rng.normal(size=len(t))).astype(np.float32)
    row[700] = np.nan
    x = SignalData(data=row[None], fs=1000.0, channels=[1])
    amp = run("Hilbert (amplitude & phase)", {"in": x})["amplitude"].data
    assert np.isnan(amp).sum() == 1
    for method in ("Rectify |x|", "RMS (moving window)", "Rectify + low-pass"):
        assert np.isnan(run("Envelope", {"in": x}, method=method)["out"].data).sum() == 1, method
    ep = rng.normal(size=(10, 1, 700)).astype(np.float32) + np.sin(2 * np.pi * 10 * np.arange(700) / 1000.0)
    ep[0, 0, 100] = np.nan
    e = EpochedData(data=ep, fs=1000.0, channels=[1], epoch_onsets=np.arange(10.0), t_pre=0.3,
                    epoch_labels=["s"] * 10)
    out = run("Epoch time-frequency", {"in": e}, method="Morlet wavelet", fmin=8.0, fmax=20.0, n_freqs=4)["out"]
    assert not np.isnan(out.ersp).any() and not np.isnan(out.itc).any()


def test_a_psd_segment_shorter_than_two_samples():
    x = SignalData(data=np.random.default_rng(4).normal(size=(1, 2000)).astype(np.float32), fs=500.0, channels=[1])
    assert len(run("Spectral analysis", {"in": x}, segment=0.001)["psd"].freqs) >= 2
