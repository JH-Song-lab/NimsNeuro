"""Time-frequency methods: STFT / Morlet wavelet / Multitaper in the Spectral analysis spectrogram and the
Epoch time-frequency block (ERSP / ITC), the analysis functions behind them, and their scopes / window
with log-spaced frequency axes (offscreen GUI)."""
import dataclasses
import os
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from scipy import signal

from nims.core import load_plugins
from nims.core.params import describe, from_dict
from nims.core.registry import PROCESSORS
from nims.core.warnings import collect
from nims.data import DataObject, EpochedData, SignalData, SpectrogramData
from nims.data.annotations import annotate
from nims.data.epoch_tfr import EpochTfrData
from nims.analysis.spectral.multitaper import dpss_tapers, n_tapers
from nims.analysis.spectral.sliding_fft import tapered_spectrogram
from nims.analysis.spectral.wavelet import (cycles_per_frequency, frequency_grid, wavelet_spectrogram)

load_plugins()
FS = 1000.0
METHODS = ["STFT", "Morlet wavelet", "Multitaper"]


def run(name, inputs, **params):
    spec = PROCESSORS[name]
    return spec.run(spec.params_cls(**params), inputs)


def viewer(x, **params):
    return run("Spectral analysis", {"in": x, "raw": None}, segment=1.0, **params)["spectrogram"]


def burst_signal(seconds=4.0, f=40.0, seed=0):
    """Noise + a 40 Hz burst (amplitude 10) between 1 and 2 s."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * FS)) / FS
    x = rng.normal(0, 1, len(t))
    on = (t >= 1.0) & (t < 2.0)
    x[on] += 10 * np.sin(2 * np.pi * f * t[on])
    return SignalData(data=x[None].astype(np.float32), fs=FS, channels=[1])


def band(sg, f_lo, f_hi, t_lo, t_hi):
    fi = (sg.freqs >= f_lo) & (sg.freqs <= f_hi)
    ti = (sg.times >= t_lo) & (sg.times <= t_hi)
    return float(np.nanmean(sg.sxx[0][np.ix_(fi, ti)]))


# --- Spectral analysis spectrogram -------------------------------------------------------------------
def test_40hz_burst_found_by_every_method():
    x = burst_signal()
    for m in METHODS:
        sg = viewer(x, spec_method=m)
        assert isinstance(sg, SpectrogramData) and sg.method == m and sg.channels == [1]
        inside = band(sg, 35, 45, 1.2, 1.8)
        assert inside > 30 * band(sg, 35, 45, 2.4, 3.8), m          # in time: only during the burst
        assert inside > 30 * band(sg, 70, 90, 1.2, 1.8), m          # in frequency: only near 40 Hz
        ti = (sg.times >= 1.2) & (sg.times <= 1.8)
        peak = sg.freqs[np.argmax(np.nanmean(sg.sxx[0][:, ti], axis=1))]
        assert 36 <= peak <= 44, (m, peak)
        on = sg.times[np.nanmean(sg.sxx[0][(sg.freqs >= 35) & (sg.freqs <= 45)], axis=0) > inside / 4]
        assert 0.8 <= on.min() <= 1.2 and 1.8 <= on.max() <= 2.2, (m, on.min(), on.max())


def test_stft_stays_the_default_and_unchanged():
    p = from_dict(PROCESSORS["Spectral analysis"].params_cls, {"window": 256, "overlap": 50.0})  # old workspace
    assert p.spec_method == "STFT"
    x = burst_signal()
    sg = viewer(x)
    assert sg.method == "STFT"
    np.testing.assert_allclose(sg.sxx[0], signal.spectrogram(x.data[0], fs=FS, nperseg=256, noverlap=128)[2],
                               rtol=1e-5)
    assert sg.history[-1] == {"op": "Spectrogram", "window": 256, "overlap": 50.0, "channels": "1"}
    # only the chosen method's settings are shown
    fields = {f.name: f for f in describe(PROCESSORS["Spectral analysis"].params_cls)}
    shown = lambda p: {n for n, f in fields.items() if f.shown(p)}  # noqa: E731
    assert {"window", "overlap"} <= shown(p) and not {"mt_nw", "wl_fmin", "wl_cycles"} & shown(p)
    w = dataclasses.replace(p, spec_method="Morlet wavelet")
    assert {"wl_fmin", "wl_fmax", "wl_n_freqs", "wl_spacing", "wl_cycles", "wl_step_ms"} <= shown(w)
    assert "window" not in shown(w) and "wl_cycles_max" not in shown(w)
    assert "wl_cycles_max" in shown(dataclasses.replace(w, wl_cycles_mode="increasing"))
    assert {"window", "overlap", "mt_nw", "mt_tapers"} <= shown(dataclasses.replace(p, spec_method="Multitaper"))


def test_spectral_viewer_wavelet_settings_and_memo():
    x = burst_signal()
    sg = viewer(x, spec_method="Morlet wavelet", wl_fmin=5, wl_fmax=100, wl_n_freqs=12, wl_spacing="log",
                wl_step_ms=20)
    np.testing.assert_allclose(sg.freqs, np.geomspace(5, 100, 12))
    np.testing.assert_allclose(np.diff(sg.times), 0.02)
    assert len(sg.times) == 200
    lin = viewer(x, spec_method="Morlet wavelet", wl_fmin=10, wl_fmax=100, wl_n_freqs=10, wl_spacing="linear")
    np.testing.assert_allclose(lin.freqs, np.linspace(10, 100, 10))
    # a new setting recomputes, the same settings are memoised
    a = viewer(x, spec_method="Multitaper", mt_nw=2.0)
    assert viewer(x, spec_method="Multitaper", mt_nw=2.0) is a
    assert viewer(x, spec_method="Multitaper", mt_nw=4.0) is not a
    # the top frequency is kept below Nyquist (warning), wrong order is an error
    with collect() as w:
        top = viewer(x, spec_method="Morlet wavelet", wl_fmax=800)
    assert top.freqs.max() < FS / 2 and any("half the sampling rate" in m for m in w.messages)
    try:
        viewer(x, spec_method="Morlet wavelet", wl_fmin=50, wl_fmax=20)
    except ValueError as e:
        assert "frequency" in str(e)
    else:
        raise AssertionError("ValueError expected")


def test_wavelet_resolution_changes_with_cycles():
    t = np.arange(int(4 * FS)) / FS
    tone = np.sin(2 * np.pi * 40 * t)
    freqs = np.linspace(20, 60, 81)

    def width(cycles):  # frequency spread (Hz) of a pure 40 Hz tone at half the peak power
        _, p = wavelet_spectrogram(tone, FS, freqs, cycles, 0.01)
        prof = np.median(p[:, 100:300], axis=1)
        return np.ptp(freqs[prof >= prof.max() / 2])

    def duration(cycles):  # time spread (s) of a 2 ms click at 40 Hz
        click = np.zeros_like(t)
        click[2000:2002] = 1.0
        tt, p = wavelet_spectrogram(click, FS, np.array([40.0]), cycles, 0.002)
        return np.ptp(tt[p[0] >= p[0].max() / 2])

    assert width(3) > 2.5 * width(12)          # more cycles: finer frequency resolution
    assert duration(3) < duration(12) / 2.5    # ... and coarser time resolution
    c = cycles_per_frequency(np.array([4.0, 22.0, 40.0]), 3, "increasing", 9)
    np.testing.assert_allclose(c, [3, 6, 9])
    np.testing.assert_allclose(cycles_per_frequency(np.array([4.0, 40.0]), 3, "fixed", 9), [3, 3])
    np.testing.assert_allclose(frequency_grid(2, 32, 5, "log"), [2, 4, 8, 16, 32])


def test_wavelet_amplitude_decimation_and_bad_intervals():
    fs = 30000.0
    t = np.arange(int(fs * 3)) / fs
    for f in (40.0, 3000.0):    # low frequencies run on a decimated copy, high ones at full rate
        _, p = wavelet_spectrogram(2 * np.sin(2 * np.pi * f * t), fs, np.array([f]), 7, 0.01)
        assert np.isclose(np.median(p[0]), 4.0, rtol=0.03), (f, np.median(p[0]))   # amplitude 2 -> power 4
    x = annotate(burst_signal(), intervals=[[2.5, 3.0]])
    sg = viewer(x, spec_method="Morlet wavelet", wl_fmin=10, wl_fmax=100, wl_n_freqs=8)
    bad = (sg.times > 2.5) & (sg.times < 3.0)
    assert np.isnan(sg.sxx[0][:, bad]).all() and np.isfinite(sg.sxx[0][:, ~bad & (sg.times < 2.4)]).all()
    mt = viewer(x, spec_method="Multitaper")
    assert np.isnan(mt.sxx).any() and np.isfinite(mt.sxx[0][:, mt.times < 2.3]).all()


def test_multitaper_tapers_and_scaling():
    assert n_tapers(3.0) == 5 and n_tapers(2.5) == 4 and n_tapers(3.0, 2) == 2
    tp = dpss_tapers(256, 3.0)
    assert tp.shape == (5, 256)
    np.testing.assert_allclose((tp ** 2).sum(axis=1), 1.0, rtol=1e-6)
    np.testing.assert_allclose(tp @ tp.T, np.eye(5), atol=1e-6)   # orthonormal
    # white noise: multitaper and STFT give the same density level (2 σ² / fs one-sided)
    x = np.random.default_rng(1).normal(0, 3, (1, 60000))
    f, t, p = tapered_spectrogram(x, FS, tp, 128)
    ref = signal.spectrogram(x, fs=FS, nperseg=256, noverlap=128)
    assert p.shape == ref[2].shape and np.allclose(t, ref[1])
    mid = (f > 20) & (f < 480)
    assert np.isclose(p[0][mid].mean(), 2 * 9 / FS, rtol=0.05)
    assert np.isclose(ref[2][0][mid].mean(), 2 * 9 / FS, rtol=0.05)
    assert p[0][mid].std() < 0.7 * ref[2][0][mid].std()                       # less noisy estimate
    for bad in (dict(nw=200.0), dict(nw=3.0, tapers=500)):
        try:
            dpss_tapers(256, **bad)
        except ValueError:
            pass
        else:
            raise AssertionError(bad)


# --- Epoch time-frequency ---------------------------------------------------------------------------
def burst_epochs(locked=False, n=30, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(1.5 * FS)) / FS - 0.5
    data = rng.normal(0, 1, (n, 2, len(t)))
    on = (t > 0.2) & (t < 0.5)
    for e in range(n):
        phase = 0.0 if locked else rng.uniform(0, 2 * np.pi)
        data[e, 0, on] += 5 * np.sin(2 * np.pi * 20 * t[on] + phase)  # 20 Hz burst, channel 1 only
    return EpochedData(data=data.astype(np.float32), fs=FS, channels=[1, 2], t_pre=0.5,
                       epoch_onsets=np.arange(n) * 2.0, epoch_labels=["x"] * n)


def test_epoch_tfr_every_method_finds_the_burst():
    E = burst_epochs()
    L = burst_epochs(locked=True)
    for m in METHODS:
        r = run("Epoch time-frequency", {"in": E}, method=m, fmin=5, fmax=60)["out"]
        assert isinstance(r, EpochTfrData) and r.method == m and r.unit == "%"
        z = np.nan_to_num(r.ersp[0], nan=-np.inf)
        fi, ti = np.unravel_index(np.argmax(z), z.shape)
        assert 15 <= r.freqs[fi] <= 25 and 0.2 <= r.times[ti] <= 0.5, (m, r.freqs[fi], r.times[ti])
        assert r.ersp[0, fi, ti] > 1000 and r.ersp[0, fi, ti] > 5 * np.nanmax(np.abs(r.ersp[1])), m
        # ITC: phase-locked ≈ 1, random phase ≈ 0 (≈ 1/√30 by chance)
        lk = run("Epoch time-frequency", {"in": L}, method=m, fmin=20, fmax=20, n_freqs=1)["out"]
        rd = run("Epoch time-frequency", {"in": E}, method=m, fmin=20, fmax=20, n_freqs=1)["out"]
        at = np.argmin(abs(lk.times - 0.35))
        assert lk.freqs[0] == 20 and lk.itc[0, 0, at] > 0.95, (m, lk.itc[0, 0, at])
        assert rd.itc[0, 0, at] < 0.4 and np.nanmean(rd.itc[1, 0]) < 0.4, m
        # amplitude scale: a sine of amplitude 5 has power 25 (no baseline)
        p = run("Epoch time-frequency", {"in": E}, method=m, fmin=20, fmax=20, n_freqs=1, baseline="none")["out"]
        assert np.isclose(p.ersp[0, 0, at], 25, rtol=0.2), (m, p.ersp[0, 0, at])


def test_epoch_tfr_window_methods_details():
    E = burst_epochs(n=8)
    r = run("Epoch time-frequency", {"in": E}, method="STFT", fmin=4, fmax=40, window_ms=200)["out"]
    np.testing.assert_allclose(r.freqs, np.arange(5, 41, 5))               # Fourier bins of a 0.2 s window
    edge = (r.times < -0.5 + 0.1 - 1e-9) | (r.times > 1.0 - 0.1)
    assert np.isnan(r.ersp[:, :, edge]).all() and np.isfinite(r.ersp[:, :, ~edge]).all()
    mt = run("Epoch time-frequency", {"in": E}, method="Multitaper", fmin=4, fmax=40, nw=3, tapers=0)["out"]
    assert mt.ersp.shape == r.ersp.shape and mt.history[-1]["method"] == "Multitaper"
    for kw, msg in ((dict(window_ms=2000), "longer than the epoch"),
                    (dict(window_ms=20, fmin=4, fmax=40), "none between"),
                    (dict(window_ms=1100), "baseline")):
        try:
            run("Epoch time-frequency", {"in": E}, method="STFT", **{"fmin": 15, "fmax": 30, **kw})
        except ValueError as e:
            assert msg in str(e), (kw, str(e))
        else:
            raise AssertionError(kw)
    # wavelet with cycles increasing with frequency; old workspaces keep the wavelet method
    inc = run("Epoch time-frequency", {"in": E}, fmin=5, fmax=40, n_freqs=6, cycles_mode="increasing",
              cycles=3, cycles_max=8)["out"]
    assert inc.method == "Morlet wavelet" and np.isfinite(inc.ersp).all()
    old = from_dict(PROCESSORS["Epoch time-frequency"].params_cls, {"fmin": 4.0, "cycles": 3.0})
    assert old.method == "Morlet wavelet" and old.cycles_mode == "fixed"
    with collect() as w:
        run("Epoch time-frequency", {"in": E}, fmin=1, fmax=40, n_freqs=3, cycles_mode="increasing", cycles=7,
            cycles_max=7.5)
    assert any("longer than the epoch" in m for m in w.messages)
    with tempfile.TemporaryDirectory() as tmp:
        f = os.path.join(tmp, "tfr.npz")
        mt.save(f)
        back = DataObject.load(f)
        assert isinstance(back, EpochTfrData) and back.method == "Multitaper"
        np.testing.assert_array_equal(np.isnan(back.ersp), np.isnan(mt.ersp))
        sg = viewer(burst_signal(), spec_method="Morlet wavelet")
        f = os.path.join(tmp, "sg.npz")
        sg.save(f)
        back = DataObject.load(f)
        assert back.method == "Morlet wavelet" and np.allclose(back.freqs, sg.freqs)


# --- scopes and window (offscreen) -------------------------------------------------------------------
def _app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_scopes_draw_log_and_even_frequency_axes():
    app = _app()
    from nims.gui.scopes.epoch_tfr import EpochTfrScope
    from nims.gui.scopes.spectrogram import FreqAxis, SpectrogramScope, nice_ticks
    ax = FreqAxis(np.geomspace(2, 200, 40))
    assert not ax.even and ax.y(2) == 0.5 and np.isclose(ax.y(200), 39.5)
    ys = [ax.y(v) for v in (2, 5, 10, 50, 100)]
    assert all(np.diff(ys) > 0)
    assert [v for _, v in ax.ticks()][:3] == ["2", "5", "10"]
    assert nice_ticks(3, 120) == [5, 10, 20, 50, 100]
    assert FreqAxis(np.linspace(0, 500, 129)).even and FreqAxis(np.linspace(0, 500, 129)).y(100) == 100
    x = burst_signal()
    wl = viewer(x, spec_method="Morlet wavelet")
    s = SpectrogramScope(wl)
    assert not s.axis.even and s.plot.getAxis("left")._tickLevels is not None
    s.f_hi.setValue(50)
    lo, hi = s.plot.viewRange()[1]
    assert np.isclose(hi, s.axis.y(50), atol=0.05) and lo <= 0.05
    s.update_data(viewer(x))                                             # STFT: back to a Hz axis
    assert s.axis.even and s.plot.getAxis("left")._tickLevels is None
    s.close()
    E = burst_epochs(n=5)
    for m in METHODS:
        r = run("Epoch time-frequency", {"in": E}, method=m, fmin=5, fmax=40)["out"]
        sc = EpochTfrScope(r)
        assert sc.values().shape == (len(r.freqs), len(r.times)) and m in sc.info.text()
        sc.show_itc(True)
        lo, hi = sc.colorbar.levels()
        assert np.isfinite([lo, hi]).all() and hi > lo
        sc.close()
    one = run("Epoch time-frequency", {"in": E}, method="STFT", fmin=20, fmax=20)["out"]
    sc = EpochTfrScope(one)                                              # a single frequency still draws
    lo, hi = sc.plot.viewRange()[1]
    assert lo < 20 < hi
    sc.close()
    app.processEvents()


def _pump(app, cond, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    app.processEvents()
    return cond()


def test_spectral_viewer_window_method_choice():
    app = _app()
    from nims.graph.model import DataNode, ProcessorNode
    from nims.gui.main_window.window import MainWindow
    mw = MainWindow()
    g = mw.graph
    d = g.add_node(DataNode())
    d.data = burst_signal(seconds=6.0)
    fv = g.add_node(ProcessorNode("Spectral analysis", {"segment": 1.0}))
    g.connect(d, "out", fv, "in")
    w = mw.open_viewer(fv)
    try:
        assert _pump(app, lambda: w._sg is not None), w._status.text()
        form = w._sg_form
        assert form.isRowVisible(w.window_pts) and not form.isRowVisible(w.wl_fmin)
        assert not form.isRowVisible(w.mt_nw)
        first = w._sg
        w.method.setCurrentText("Morlet wavelet")
        assert fv.params.spec_method == "Morlet wavelet"
        assert _pump(app, lambda: w._sg is not first and w._sg.method == "Morlet wavelet"), w._status.text()
        assert form.isRowVisible(w.wl_fmin) and form.isRowVisible(w.wl_cycles)
        assert not form.isRowVisible(w.window_pts) and not form.isRowVisible(w.wl_cycles_max)
        assert not w._axis.even and "Morlet wavelet" in w.title.text()
        lo, hi = w.sg_plot.viewRange()[1]
        assert lo >= -0.01 and hi <= len(w._sg.freqs) + 0.01            # rows, not Hz
        w.wl_cycles_mode.setCurrentText("increasing")
        assert form.isRowVisible(w.wl_cycles_max)
        wl = w._sg
        w.wl_n.setValue(20)
        assert _pump(app, lambda: w._sg is not wl and len(w._sg.freqs) == 20)
        w.method.setCurrentText("Multitaper")
        assert _pump(app, lambda: w._sg.method == "Multitaper")
        assert form.isRowVisible(w.mt_nw) and form.isRowVisible(w.window_pts) and not form.isRowVisible(w.wl_n)
        assert w._axis.even and "multitaper" in w.title.text()
        w.mt_tapers.setValue(2)
        assert fv.params.mt_tapers == 2
    finally:
        w.close()
        mw.live.wait(5000)
        mw.dirty = False
        mw.close()
