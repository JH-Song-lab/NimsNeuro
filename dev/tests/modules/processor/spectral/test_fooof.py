"""FOOOF (specparam): aperiodic exponent and peaks recovered from known spectra; block table and window."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402

from nims.modlib.internal.spectral.specparam import KNEE, fit_spectrum, gaussians  # noqa: E402
from nims.framework.core import load_plugins  # noqa: E402
from nims.framework.core.params import from_dict  # noqa: E402
from nims.framework.core.registry import PROCESSORS  # noqa: E402
from nims.framework.datatype import SignalData, SpectrumData  # noqa: E402
from nims.framework.datatype.annotations import annotate  # noqa: E402
from nims.framework.core.block_plot import plot_of  # noqa: E402

from helpers.spike import _pump, close, main_window  # noqa: E402

load_plugins()
NAME = "FOOOF (specparam)"
F = np.arange(0, 100.25, 0.25)


def log_spectrum(exponent=1.5, knee=0.0, peaks=((10, 0.8, 1.0), (22, 0.4, 2.0)), noise=0.02, seed=0):
    f = np.maximum(F, 0.25)
    g = gaussians(f, *[v for pk in peaks for v in pk]) if peaks else 0.0
    return 2 - np.log10(knee + f ** exponent) + g + np.random.default_rng(seed).normal(0, noise, len(F))


def spectrum(rows):
    return SpectrumData(freqs=F, psd=10 ** np.vstack(rows), fs=1000.0, channels=list(range(1, len(rows) + 1)))


def run(s, **params):
    spec = PROCESSORS[NAME]
    return spec.run(from_dict(spec.params_cls, params), {"in": s})["table"]


def test_fit_recovers_exponent_and_peaks():
    for seed in range(3):
        fit = fit_spectrum(F, 10 ** log_spectrum(seed=seed), (1, 60), min_peak_height=0.1)
        assert abs(fit.exponent - 1.5) < 0.05 and abs(fit.offset - 2) < 0.1 and fit.r_squared > 0.99
        assert len(fit.peaks) == 2
        (cf1, pw1, bw1), (cf2, pw2, bw2) = fit.peaks
        assert abs(cf1 - 10) < 0.3 and abs(pw1 - 0.8) < 0.1 and abs(bw1 - 2.0) < 0.4
        assert abs(cf2 - 22) < 0.5 and abs(bw2 - 4.0) < 0.8
    knee = fit_spectrum(F, 10 ** log_spectrum(knee=20, seed=1), (1, 60), KNEE, min_peak_height=0.1)
    assert knee.knee and knee.knee_value > 0 and knee.r_squared > 0.99 and abs(knee.peaks[0][0] - 10) < 0.3
    flat = fit_spectrum(F, 10 ** log_spectrum(peaks=(), seed=2), (1, 60), min_peak_height=0.1)
    assert len(flat.peaks) == 0
    try:
        fit_spectrum(F, 10 ** log_spectrum(), (1, 2))
        raise AssertionError("too few frequencies must be refused")
    except ValueError as e:
        assert "fewer than 8" in str(e)


def test_block_rows_bad_channels_and_window():
    s = spectrum([log_spectrum(1.2), log_spectrum(2.0, seed=1), log_spectrum(1.5, seed=2)])
    df = run(s, f_hi=60.0).df
    assert list(df["channel"]) == [1, 2, 3] and "knee" not in df.columns
    assert np.allclose(df["exponent"], [1.2, 2.0, 1.5], atol=0.06) and list(df["n_peaks"]) == [2, 2, 2]
    assert np.allclose(df["peak_freq_hz"], 10, atol=0.3)
    peaks = run(s, f_hi=60.0, rows="per peak").df
    assert len(peaks) == 6 and list(peaks["peak"][:2]) == [1, 2] and peaks["freq_hz"].iloc[1] > 20
    assert "knee" in run(s, aperiodic=KNEE).df.columns
    assert list(run(annotate(s, channels=[2])).df["channel"]) == [1, 3]
    assert list(run(s, channels="3").df["channel"]) == [3]
    for bad in (dict(f_lo=50.0, f_hi=10.0), dict(width_lo=5.0, width_hi=1.0)):
        try:
            run(s, **bad)
            raise AssertionError(f"{bad} must be refused")
        except ValueError:
            pass
    # from a recording through Spectral analysis: 1/f-like noise plus a 10 Hz rhythm
    rng = np.random.default_rng(5)
    n = 60000
    white = rng.normal(0, 1, n)
    pink = np.fft.irfft(np.fft.rfft(white) / np.sqrt(np.maximum(np.fft.rfftfreq(n, 1e-3), 1.0)), n) * 20
    t = np.arange(n) / 1000.0
    x = SignalData(data=np.vstack([pink + 3 * np.sin(2 * np.pi * 10 * t)]).astype(np.float32), fs=1000.0,
                   channels=[1])
    sa = PROCESSORS["Spectral analysis"]
    psd = sa.run(sa.params_cls(segment=2.0), {"in": x})["psd"]
    real = run(psd, f_lo=2.0, f_hi=40.0)
    assert abs(real.df["peak_freq_hz"].iloc[0] - 10) < 0.5 and 0.6 < real.df["exponent"].iloc[0] < 1.4
    view = plot_of(real)
    assert view.channels == [1] and len(view.fits[0].peaks) >= 1
    # the window
    from nims.framework.graph.model import DataNode, ProcessorNode
    app, mw = main_window()
    d = mw.graph.add_node(DataNode())
    d.data = s
    node = mw.graph.add_node(ProcessorNode(NAME, {"f_hi": 60.0}))
    mw.graph.connect(d, "out", node, "in")
    w = mw.open_viewer(node)
    try:
        assert _pump(app, lambda: w.view is not None and w.channel_combo.count() == 3)
        assert len(w.plot.plotItem.listDataItems()) == 4 and "exponent" in w.info.text()
        w.logx_box.setChecked(True)
        assert w.plot.plotItem.ctrl.logXCheck.isChecked()
    finally:
        close(w, mw)
