"""Frequency filter: every design passes and stops where it should, design settings, FIR, readable errors."""
import numpy as np
from scipy import signal

from nims.framework.core import load_plugins
from nims.framework.core.params import from_dict, result_dict
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.warnings import collect
from nims.framework.datatype import SignalData
from nims.modules.processor.filter.frequency_filter import BESSEL, BUTTER, CHEBY1, CHEBY2, DESIGNS, ELLIP, FIR, fir_taps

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
        # the history step and the result key name the design; settings it does not use are left out
        assert set(y.history[-1]) == {"op", "mode", "design", "low", "high", "order", "zero_phase"}
    spec = PROCESSORS["Frequency filter"]
    assert set(result_dict(from_dict(spec.params_cls, {}))) == {"mode", "design", "low", "high", "order",
                                                                 "zero_phase"}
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
    from nims.framework.core.params import describe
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

import numpy as np
from scipy import signal

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.warnings import collect
from nims.framework.datatype import SignalData

from helpers.analysis import ANALYSES, run_analysis  # noqa: E402

load_plugins()
FS_SPIKY = 20000.0


def run_out(name, x, **params):
    if name in ANALYSES:  # former blocks, now algorithms used by the viewers
        return run_analysis(name, x, **params)
    spec = PROCESSORS[name]
    p = spec.params_cls(**params)
    return spec.run(p, {"in": x})["out"]


def spiky_signal(n_ch=4, seconds=2.0, seed=1):
    """Noise plus negative and positive spikes at known places."""
    rng = np.random.default_rng(seed)
    n = int(FS_SPIKY * seconds)
    data = rng.normal(0, 5, size=(n_ch, n))
    shape_a = -80 * np.exp(-0.5 * ((np.arange(40) - 20) / 3) ** 2)          # negative spike
    shape_b = 90 * np.exp(-0.5 * ((np.arange(40) - 20) / 6) ** 2)          # wider, other sign
    for ch in range(n_ch):
        for k, pos in enumerate(range(1000, n - 1000, 997)):
            data[ch, pos:pos + 40] += shape_a if k % 2 == 0 else shape_b * (-1 if ch % 2 else 1)
    return SignalData(data=data.astype(np.float32), fs=FS_SPIKY, channels=list(range(1, n_ch + 1)))


def test_frequency_filter_types_and_nyquist():
    x = spiky_signal(n_ch=2, seconds=0.5)
    d64 = x.data.astype(np.float64)
    cases = [("Band-pass", dict(low=300.0, high=3000.0), ([300, 3000], "bandpass")),
             ("High-pass", dict(low=300.0, high=3000.0), (300, "highpass")),   # High cut ignored
             ("Low-pass", dict(low=300.0, high=3000.0), (3000, "lowpass"))]
    for mode, kw, (wn, btype) in cases:
        sos = signal.butter(4, wn, btype=btype, fs=FS_SPIKY, output="sos")
        np.testing.assert_allclose(run_out("Frequency filter", x, mode=mode, **kw).data,
                                   signal.sosfiltfilt(sos, d64, axis=-1), rtol=1e-4, atol=1e-3, err_msg=mode)
    with collect() as w:  # High cut above Nyquist: high-pass only, with a warning
        y = run_out("Frequency filter", x, low=300.0, high=15000.0)
    assert any("Nyquist" in m for m in w.messages)
    sos = signal.butter(4, 300, btype="highpass", fs=FS_SPIKY, output="sos")
    np.testing.assert_allclose(y.data, signal.sosfiltfilt(sos, d64, axis=-1), rtol=1e-4, atol=1e-3)
    for kw, fragment in ((dict(mode="Low-pass", high=15000.0), "below Nyquist"),
                         (dict(low=3000.0, high=300.0), "must be below High cut"),
                         (dict(mode="High-pass", low=0.0), "above 0 Hz")):
        try:
            run_out("Frequency filter", x, **kw)
            raise AssertionError(kw)
        except ValueError as e:
            assert fragment in str(e), (kw, str(e))


# --- a long signal still in its file (large recordings) -----------------------------------------------------
def test_filtering_a_signal_in_its_file_equals_filtering_it_whole_bit_for_bit():
    from nims.framework.datatype.lazy import ComputedArray
    from nims.modlib.internal import filter_stream
    from tests.helpers.in_file import in_file
    rng = np.random.default_rng(5)
    x = SignalData(data=(rng.normal(size=(3, 30_000)) * 40).astype(np.float32), fs=20000.0, channels=[1, 2, 3])
    step = filter_stream.STEP
    filter_stream.STEP = 2048                       # many kept states on a short signal
    try:
        for params in [dict(), dict(zero_phase=False), dict(mode="High-pass", design=CHEBY1, low=200.0),
                       dict(mode="Low-pass", design=ELLIP, high=1500.0, order=3), dict(design=BESSEL, order=2)]:
            whole = sig("Frequency filter", x, **params)
            with in_file(x, piece_bytes=3 * 4 * 5000) as y:
                pieces = sig("Frequency filter", y, **params)
                assert isinstance(pieces.data, ComputedArray)
                np.testing.assert_array_equal(np.asarray(pieces.data), whole.data, err_msg=str(params))
                for a, b in [(0, 37), (2040, 2060), (10_001, 17_777), (29_990, 30_000)]:   # parts across states
                    np.testing.assert_array_equal(pieces.data[[2, 0], a:b], whole.data[[2, 0], a:b],
                                                  err_msg=f"{params} {a}-{b}")
            fir = dict(design=FIR, fir_taps=101)        # FIR: computed on the whole signal (read first)
            with in_file(x) as y:
                np.testing.assert_array_equal(sig("Frequency filter", y, **fir).data,
                                              sig("Frequency filter", x, **fir).data)
    finally:
        filter_stream.STEP = step
