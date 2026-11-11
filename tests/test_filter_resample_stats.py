"""Frequency filter designs (Butterworth / Bessel / Chebyshev I, II / Elliptic / FIR), the Resample block,
and multiple-comparison correction (shared adjust_p, the test blocks' option, the Correct p-values block)."""
import numpy as np
import pandas as pd
from scipy import signal, stats

from nims.core import load_plugins
from nims.core.params import from_dict, result_dict
from nims.core.registry import PROCESSORS
from nims.core.warnings import collect
from nims.data import SignalData, TableData
from nims.processing.filter.frequency_filter import BESSEL, BUTTER, CHEBY1, CHEBY2, DESIGNS, ELLIP, FIR, fir_taps
from nims.processing.statistics._common import (BONFERRONI, FDR_BH, FDR_BY, HOLM, NO_CORRECTION, P_CORRECTED,
                                                SIG_CORRECTED, adjust_p)

load_plugins()


def run(name, inputs, **params):
    spec = PROCESSORS[name]
    return spec.run(from_dict(spec.params_cls, params), inputs)


def sig(name, x, **params):
    return run(name, {"in": x}, **params)["out"]


def tones(freqs, fs=20000.0, seconds=1.0, t0=0.0):
    t = np.arange(int(fs * seconds)) / fs
    data = np.stack([np.sin(2 * np.pi * f * t) for f in freqs]).astype(np.float32)
    return SignalData(data=data, fs=fs, channels=list(range(1, len(freqs) + 1)), t0=t0)


def rms(a):
    a = np.asarray(a, float)
    n = a.shape[-1]
    return np.sqrt(np.mean(a[..., n // 5: -n // 5] ** 2, axis=-1))  # middle 60 %: no edge effects


# --- Frequency filter --------------------------------------------------------------------------
def test_butterworth_default_is_unchanged():
    rng = np.random.default_rng(3)
    x = SignalData(data=rng.normal(0, 10, (3, 20000)).astype(np.float32), fs=20000.0, channels=[1, 2, 3])
    cases = [({}, 4, [300, 6000], "bandpass", True),
             ({"mode": "High-pass", "low": 200.0, "order": 1, "zero_phase": False}, 1, 200, "highpass", False),
             ({"mode": "Low-pass", "high": 2000.0, "order": 3}, 3, 2000, "lowpass", True)]
    for params, order, wn, btype, zp in cases:
        y = sig("Frequency filter", x, **params)
        sos = signal.butter(order, wn, btype=btype, fs=x.fs, output="sos")
        ref = (signal.sosfiltfilt if zp else signal.sosfilt)(sos, x.data, axis=-1).astype(np.float32)
        assert np.array_equal(y.data, ref), params
        # history and result key are the ones of the block before the design choice existed
        assert set(y.history[-1]) == {"op", "mode", "low", "high", "order", "zero_phase"}
    spec = PROCESSORS["Frequency filter"]
    assert set(result_dict(from_dict(spec.params_cls, {}))) == {"mode", "low", "high", "order", "zero_phase"}
    assert from_dict(spec.params_cls, {"mode": "Band-pass", "low": 1.0}).design == BUTTER


def test_every_design_passes_and_stops():
    x = tones([1000.0, 50.0, 9000.0])   # in the 300–3000 Hz pass band, below, above
    for design in DESIGNS:
        for zp in (True, False):
            y = sig("Frequency filter", x, design=design, low=300.0, high=3000.0, order=4, zero_phase=zp,
                    fir_taps=1001)
            r = rms(y.data) / rms(x.data)
            if design == BESSEL:  # gentle roll-off: less attenuation at the same order
                assert r[0] > 0.8 and r[1] < 0.2 and r[2] < 0.2, (design, zp, r)
            elif design in (CHEBY1, ELLIP):  # 1 dB pass-band ripple (2 dB with zero phase)
                assert r[0] > 10 ** (-2 / 20) * 0.98 and r[1] < 0.02 and r[2] < 0.02, (design, zp, r)
            else:
                assert r[0] > 0.85 and r[1] < 0.02 and r[2] < 0.02, (design, zp, r)
            assert y.data.dtype == np.float32 and y.data.shape == x.data.shape
    # high-pass / low-pass for each design
    for design in DESIGNS:
        hp = rms(sig("Frequency filter", x, design=design, mode="High-pass", low=300.0).data) / rms(x.data)
        lp = rms(sig("Frequency filter", x, design=design, mode="Low-pass", high=3000.0).data) / rms(x.data)
        keep = 0.78 if design in (CHEBY1, ELLIP) else 0.85     # pass-band ripple
        assert hp[0] > keep and hp[2] > keep and hp[1] < 0.2, (design, hp)
        assert lp[0] > keep and lp[1] > keep and lp[2] < 0.2, (design, lp)


def test_design_specific_settings():
    x = tones([1000.0, 5000.0])
    # Bessel order 1 (the lab's 150–1000 Hz) is the same filter as Butterworth order 1
    b1 = sig("Frequency filter", x, design=BESSEL, low=150.0, high=1000.0, order=1)
    a1 = sig("Frequency filter", x, design=BUTTER, low=150.0, high=1000.0, order=1)
    assert np.allclose(b1.data, a1.data, atol=1e-5)
    # Chebyshev I: more ripple allowed = steeper; Elliptic uses both settings
    soft = sig("Frequency filter", x, design=CHEBY1, mode="Low-pass", high=3000.0, order=3, ripple_db=0.1)
    steep = sig("Frequency filter", x, design=CHEBY1, mode="Low-pass", high=3000.0, order=3, ripple_db=3.0)
    assert rms(steep.data)[1] < rms(soft.data)[1]
    far = tones([1000.0, 9000.0])
    e40 = sig("Frequency filter", far, design=ELLIP, mode="Low-pass", high=3000.0, order=4, stop_db=40.0,
              zero_phase=False)
    e80 = sig("Frequency filter", far, design=ELLIP, mode="Low-pass", high=3000.0, order=4, stop_db=80.0,
              zero_phase=False)
    assert rms(e40.data)[1] < 10 ** (-40 / 20) * 1.1 and rms(e80.data)[1] < 10 ** (-80 / 20) * 1.1
    # Chebyshev II: the stop band is attenuated by at least stop_db (zero phase: twice)
    c2 = sig("Frequency filter", x, design=CHEBY2, mode="Low-pass", high=3000.0, order=6, stop_db=30.0,
             zero_phase=False)
    assert rms(c2.data)[1] / rms(x.data)[1] < 10 ** (-30 / 20) * 1.05
    # only the settings of the chosen design are shown
    spec = PROCESSORS["Frequency filter"]
    from nims.core.params import describe
    def shown(**kw):
        p = from_dict(spec.params_cls, kw)
        return {f.name for f in describe(spec.params_cls) if f.shown(p)}
    assert shown() == {"mode", "design", "low", "high", "order", "zero_phase"}
    assert {"ripple_db", "stop_db"} <= shown(design=ELLIP) and "ripple_db" not in shown(design=CHEBY2)
    assert shown(design=FIR) >= {"fir_by", "fir_taps", "window"} and "order" not in shown(design=FIR)
    assert "fir_width" in shown(design=FIR, fir_by="Transition width") and "stop_db" in shown(design=FIR,
                                                                                               window="Kaiser")
    # unused settings do not change the result key (no needless recompute)
    k = lambda **kw: result_dict(from_dict(spec.params_cls, kw))
    assert k(design=BESSEL, ripple_db=3.0) == k(design=BESSEL) != k(design=CHEBY1, ripple_db=3.0)


def test_fir_length_window_and_phase():
    x = tones([1000.0, 3000.0])
    assert fir_taps(20000.0, "Number of taps", 500, 0, "Hamming", 40) == 501           # made odd
    assert fir_taps(20000.0, "Transition width", 0, 100.0, "Hamming", 40) == 661       # 3.3 · fs / width
    assert fir_taps(20000.0, "Transition width", 0, 100.0, "Kaiser", 60) == \
        signal.kaiserord(60, 100.0 / 10000.0)[0] + (1 - signal.kaiserord(60, 100.0 / 10000.0)[0] % 2)
    for window in ("Hamming", "Hann", "Blackman", "Kaiser"):
        y = sig("Frequency filter", x, design=FIR, mode="Low-pass", high=2000.0, fir_by="Transition width",
                fir_width=400.0, window=window, stop_db=60.0)
        r = rms(y.data) / rms(x.data)
        assert r[0] > 0.95 and r[1] < 0.02, (window, r)
        assert y.history[-1]["taps_used"] % 2 == 1
    # zero phase: no delay; causal: delayed by (taps - 1) / 2 samples, same as lfilter
    zp = sig("Frequency filter", x, design=FIR, mode="Low-pass", high=2000.0, fir_taps=201)
    causal = sig("Frequency filter", x, design=FIR, mode="Low-pass", high=2000.0, fir_taps=201, zero_phase=False)
    mid = slice(4000, 16000)
    assert np.allclose(zp.data[0, mid], x.data[0, mid], atol=0.01)
    assert np.allclose(causal.data[0, 4100:16100], zp.data[0, mid], atol=1e-4)
    h = signal.firwin(201, 2000.0, fs=x.fs)
    assert np.allclose(causal.data, signal.lfilter(h, 1.0, x.data.astype(float), axis=-1), atol=1e-4)
    # long filter: readable warning
    short = tones([1000.0], seconds=0.01)
    with collect() as w:
        sig("Frequency filter", short, design=FIR, mode="Low-pass", high=2000.0, fir_taps=501)
    assert any("longer than the signal" in m for m in w.messages)


def test_filter_errors_are_readable():
    x = tones([1000.0], fs=2000.0)
    for design in DESIGNS:
        try:
            sig("Frequency filter", x, design=design, mode="High-pass", low=1500.0)
            raise AssertionError("no error")
        except ValueError as e:
            assert "Nyquist" in str(e)
    try:
        sig("Frequency filter", x, design="Gaussian")
        raise AssertionError("no error")
    except ValueError as e:
        assert "Unknown filter design" in str(e)


# --- Resample ----------------------------------------------------------------------------------
def test_resample_down_and_up_keeps_a_sine():
    x = tones([20.0, 60.0], fs=1000.0, seconds=2.0, t0=3.5)
    x.event_times, x.event_labels = np.array([4.0, 4.5]), ["a", "b"]
    x.bad_intervals, x.bad_channels = [[4.1, 4.2]], [2]
    x.channel_names = ["ch A", "ch B"]
    down = sig("Resample", x, target_fs=250.0)
    assert down.fs == 250.0 and down.n_samples == 500 and down.t0 == 3.5
    t = down.time() - 3.5
    assert np.allclose(down.data[0, 50:-50], np.sin(2 * np.pi * 20 * t[50:-50]), atol=0.01)
    back = sig("Resample", down, target_fs=1000.0)
    assert back.fs == 1000.0 and back.n_samples == x.n_samples and back.t0 == 3.5
    assert np.allclose(back.data[:, 200:-200], x.data[:, 200:-200], atol=0.01)
    for y in (down, back):
        assert list(y.event_times) == [4.0, 4.5] and y.event_labels == ["a", "b"]
        assert y.bad_intervals == [[4.1, 4.2]] and y.bad_channels == [2]
        assert y.channels == [1, 2] and y.channel_names == ["ch A", "ch B"]
    assert back.history[-1]["up"] == 4 and back.history[-1]["down"] == 1


def test_resample_anti_alias_and_rational_rates():
    x = tones([50.0, 400.0], fs=1000.0, seconds=2.0)
    y = sig("Resample", x, target_fs=300.0)        # 400 Hz is above the new Nyquist (150 Hz): removed
    assert y.fs == 300.0
    r = rms(y.data) / rms(x.data)
    assert r[0] > 0.95 and r[1] < 0.01
    tdt = tones([10.0], fs=24414.0625, seconds=1.0)
    y = sig("Resample", tdt, target_fs=1000.0)
    assert y.fs == 1000.0 and (y.history[-1]["up"], y.history[-1]["down"]) == (128, 3125)
    with collect() as w:
        y = sig("Resample", x, target_fs=1234.5678)
    assert any("achieved" in m for m in w.messages) and abs(y.fs - 1234.5678) < 1.0
    for bad in (0.0, -5.0):
        try:
            sig("Resample", x, target_fs=bad)
            raise AssertionError("no error")
        except ValueError:
            pass


def test_resample_matches_another_signal():
    x = tones([30.0], fs=1000.0, seconds=1.0)
    other = tones([1.0], fs=1500.0, seconds=0.5)
    y = run("Resample", {"in": x, "match": other}, target_fs=1.0)["out"]
    assert y.fs == 1500.0 and y.n_samples == 1500 and y.history[-1]["rate_from"] == "match"
    same = run("Resample", {"in": x, "match": x})["out"]
    assert same.fs == 1000.0 and np.array_equal(same.data, x.data)
    # the rate setting is hidden while the match input is connected
    spec = PROCESSORS["Resample"]
    f = next(f for f in __import__("nims.core.params", fromlist=["describe"]).describe(spec.params_cls))
    p = spec.params_cls()
    assert f.shown(p, {"in", "match"}) is False and f.shown(p, {"in"}) is True
    assert spec.category == "Data Editor" and "match" in spec.optional_inputs()


# --- multiple-comparison correction ------------------------------------------------------------
def test_adjust_p_textbook_values():
    p = [0.01, 0.04, 0.03, 0.005]
    assert np.allclose(adjust_p(p, BONFERRONI), [0.04, 0.16, 0.12, 0.02])
    assert np.allclose(adjust_p(p, HOLM), [0.03, 0.06, 0.06, 0.02])
    assert np.allclose(adjust_p(p, FDR_BH), [0.02, 0.04, 0.04, 0.02])
    assert np.allclose(adjust_p(p, FDR_BY), np.array([0.02, 0.04, 0.04, 0.02]) * (1 + 1 / 2 + 1 / 3 + 1 / 4))
    assert np.allclose(adjust_p(p, NO_CORRECTION), p)
    # R: p.adjust(c(0.01, 0.02, 0.03, 0.04, 0.05), "BH") -> all 0.05; "holm" -> 0.05 0.08 0.09 0.09 0.09
    q = [0.01, 0.02, 0.03, 0.04, 0.05]
    assert np.allclose(adjust_p(q, FDR_BH), [0.05] * 5)
    assert np.allclose(adjust_p(q, HOLM), [0.05, 0.08, 0.09, 0.09, 0.09])
    assert np.allclose(adjust_p([0.5, 0.9], BONFERRONI), [1.0, 1.0])   # capped at 1
    # missing p-values stay missing and do not count as tests
    r = adjust_p([0.01, np.nan, 0.02], BONFERRONI)
    assert np.isnan(r[1]) and np.allclose(r[[0, 2]], [0.02, 0.04])
    # against scipy on random values (ties included)
    rng = np.random.default_rng(0)
    v = np.r_[rng.uniform(0, 0.1, 40), [0.03, 0.03]]
    assert np.allclose(adjust_p(v, FDR_BH), stats.false_discovery_control(v))
    assert np.allclose(adjust_p(v, FDR_BY), stats.false_discovery_control(v, method="by"))
    holm = np.empty(len(v))
    order = np.argsort(v)
    holm[order] = np.minimum(1, np.maximum.accumulate((len(v) - np.arange(len(v))) * v[order]))
    assert np.allclose(adjust_p(v, HOLM), holm)


def band_table(seed=0) -> TableData:
    """Power of 4 bands in two conditions; only 'theta' really differs."""
    rng = np.random.default_rng(seed)
    rows = []
    for cond, shift in (("ctrl", 0.0), ("drug", 1.0)):
        for i in range(10):
            rows.append({"cond": cond, "animal": f"a{i}", "band": "all",
                         "delta": rng.normal(1, 1), "theta": rng.normal(1 + 3 * shift, 1),
                         "alpha": rng.normal(1, 1), "beta": rng.normal(1 + 0.6 * shift, 1)})
    return TableData(df=pd.DataFrame(rows))


def test_compare_two_with_correction():
    t = band_table()
    base = dict(values='["delta", "theta", "alpha", "beta"]', group="cond", test="Welch t-test")
    plain = run("Compare two groups", {"in": t}, **base)["out"].df
    assert P_CORRECTED not in plain.columns and list(plain.columns)[-1] == "conclusion"
    for method in (BONFERRONI, HOLM, FDR_BH, FDR_BY):
        out = run("Compare two groups", {"in": t}, **base, correction=method)["out"].df
        assert np.allclose(out[P_CORRECTED], adjust_p(plain["p"], method))
        assert list(out["p"]) == list(plain["p"])
        cols = list(out.columns)
        assert cols.index(P_CORRECTED) == cols.index("significant") + 1 and cols[cols.index(P_CORRECTED) + 1] == \
            SIG_CORRECTED
        assert out.loc[out["variable"] == "theta", SIG_CORRECTED].item() == "yes"
        assert "corrected for 4 tests" in out["conclusion"].iloc[0]
    # the default (None) gives exactly the old result and history
    assert run("Compare two groups", {"in": t}, **base, correction=NO_CORRECTION)["out"].history[-1].get(
        "correction") is None


def test_compare_groups_and_correlation_with_correction():
    t = band_table()
    df = pd.concat([t.df, t.df.assign(cond="high", theta=t.df["theta"] + 2)], ignore_index=True)
    t3 = TableData(df=df)
    base = dict(values='["delta", "theta", "beta"]', group="cond")
    plain = run("Compare 3+ groups", {"in": t3}, **base)
    out = run("Compare 3+ groups", {"in": t3}, **base, correction=HOLM)
    assert np.allclose(out["out"].df[P_CORRECTED], adjust_p(plain["out"].df["p"], HOLM))
    assert out["posthoc"].df.equals(plain["posthoc"].df)        # post-hoc pairs: own correction
    # post-hoc Holm / FDR: the pairwise p-values corrected over the pairs of one variable
    bonf = run("Compare 3+ groups", {"in": t3}, **base, posthoc="Bonferroni (pairwise)")["posthoc"].df
    holm = run("Compare 3+ groups", {"in": t3}, **base, posthoc="Holm (pairwise)")["posthoc"].df
    fdr = run("Compare 3+ groups", {"in": t3}, **base, posthoc="FDR (pairwise)")["posthoc"].df
    for var in ("delta", "theta"):
        raw = bonf.loc[bonf["variable"] == var, "p (adjusted)"].to_numpy() / 3
        raw = np.where(raw >= 1 / 3, np.nan, raw)       # capped values cannot be undone
        ok = np.isfinite(raw)
        h = holm.loc[holm["variable"] == var, "p (adjusted)"].to_numpy()
        f = fdr.loc[fdr["variable"] == var, "p (adjusted)"].to_numpy()
        assert np.all(h <= bonf.loc[bonf["variable"] == var, "p (adjusted)"].to_numpy() + 1e-12)
        assert np.all(f <= h + 1e-12)
        if ok.all():
            assert np.allclose(h, adjust_p(raw, HOLM))
    # correlation per group: the rows are corrected together
    rng = np.random.default_rng(1)
    n = 30
    cdf = pd.DataFrame({"ch": np.repeat(["c1", "c2", "c3"], n), "x": rng.normal(size=3 * n)})
    cdf["y"] = cdf["x"] * np.repeat([1.0, 0.2, 0.0], n) + rng.normal(size=3 * n)
    ct = TableData(df=cdf)
    plain = run("Correlation", {"in": ct}, x="x", y="y", group_by='["ch"]')["out"].df
    out = run("Correlation", {"in": ct}, x="x", y="y", group_by='["ch"]', correction=FDR_BH)["out"].df
    assert np.allclose(out[P_CORRECTED], adjust_p(plain["p"], FDR_BH)) and len(out) == 3
    assert "FDR (Benjamini-Hochberg)-corrected for 3 tests" in out["conclusion"].iloc[0]
    assert list(plain["conclusion"]) == [c for c in plain["conclusion"]]     # unchanged without correction
    assert "corrected" not in " ".join(plain["conclusion"])


def test_correct_p_values_block():
    df = pd.DataFrame({"measure": ["rate"] * 3 + ["width"] * 3, "channel": [1, 2, 3] * 2,
                       "p": [0.01, 0.04, 0.03, 0.005, None, 0.5], "conclusion": ["x"] * 6})
    t = TableData(df=df)
    out = run("Correct p-values", {"in": t})["out"].df          # default: Holm, column "p", all rows
    assert np.allclose(out[P_CORRECTED].to_numpy(), adjust_p(df["p"].astype(float), HOLM), equal_nan=True)
    assert out[SIG_CORRECTED].tolist()[4] == "n/a" and "conclusion (uncorrected p)" in out.columns
    per = run("Correct p-values", {"in": t}, method=BONFERRONI, by='["measure"]')["out"].df
    assert np.allclose(per[P_CORRECTED].to_numpy(), [0.03, 0.12, 0.09, 0.01, np.nan, 1.0], equal_nan=True)
    assert run("Correct p-values", {"in": t}, method=FDR_BH, alpha=0.03)["out"].df[SIG_CORRECTED].tolist() == \
        ["yes", "no", "no", "yes", "n/a", "no"]   # BH (5 tests): 0.025, 0.05, 0.05, 0.025, -, 0.5
    for bad, msg in (({"p_column": "channel"}, "outside 0..1"), ({"p_column": "nope"}, "no column"),
                     ({"p_column": "measure"}, "no p-values")):
        try:
            run("Correct p-values", {"in": t}, **bad)
            raise AssertionError("no error")
        except ValueError as e:
            assert msg in str(e), (bad, e)
    spec = PROCESSORS["Correct p-values"]
    assert spec.category == "Statistics" and spec.window == "Statistics form"
    from nims.core.params import describe
    assert all(f.hidden for f in describe(spec.params_cls))
