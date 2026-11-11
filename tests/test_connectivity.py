"""Coherence and Cross-correlation blocks: known answers (scipy, a shared 20 Hz component, a delayed copy),
artifacts, pair choice, their one table (per pair, or per frequency / per lag) and their block windows
(settings next to the curves, live redraw, figure export; offscreen GUI)."""
import os
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import numpy as np
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QApplication
from scipy import signal

from nims.core import load_plugins
from nims.core.registry import PROCESSORS
from nims.core.warnings import collect
from nims.data import SignalData, TableData
from nims.data.annotations import annotate
from nims.graph import model as M
from nims.processing._block_plot import plot_of

APP = QApplication.instance() or QApplication([])
load_plugins()

from nims.gui.main_window import MainWindow  # noqa: E402  (needs the QApplication)

FS = 1000.0
COH, XC = "Coherence", "Cross-correlation"


def run(name, inputs, **params):
    spec = PROCESSORS[name]
    out = spec.run(spec.params_cls(**params), inputs)
    assert list(out) == ["table"] and isinstance(out["table"], TableData)
    return out["table"]


def expect_error(fn, *fragments):
    try:
        fn()
    except ValueError as e:
        for f in fragments:
            assert f in str(e), (f, str(e))
        return
    raise AssertionError("no error")


def pump(cond=lambda: False, timeout=5.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        APP.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    APP.processEvents()
    return bool(cond())


def sig(data, channels=None, **kw):
    data = np.asarray(data, np.float32)
    return SignalData(data=data, fs=FS, channels=channels or list(range(1, len(data) + 1)), **kw)


def tones(seconds=30.0, seed=0):
    """ch1: noise + 10 Hz; ch2, ch3: noise + a shared 20 Hz component (ch3 phase-shifted); ch4: noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(FS * seconds)) / FS
    d = rng.normal(0, 1, (4, len(t)))
    d[0] += 5 * np.sin(2 * np.pi * 10 * t)
    d[1] += 3 * np.sin(2 * np.pi * 20 * t)
    d[2] += 3 * np.sin(2 * np.pi * 20 * t + 0.8)
    return sig(d)


def rows_of(table: TableData, **match):
    df = table.df
    for k, v in match.items():
        df = df[df[k].astype(str) == str(v)]
    return df


# --- Coherence ------------------------------------------------------------------------------------------------
def test_coherence_matches_scipy_and_shared_component():
    x = tones()
    t = run(COH, {"in": x}, segment=1.0)
    c = plot_of(t)
    assert c.pairs == ["1–2", "1–3", "1–4", "2–3", "2–4", "3–4"]
    f, ref = signal.coherence(x.data[1], x.data[2], fs=FS, nperseg=1000)
    np.testing.assert_allclose(c.freqs, f)
    np.testing.assert_allclose(c.coherence[3], ref, atol=1e-5)
    k20 = int(np.argmin(np.abs(c.freqs - 20)))
    assert c.coherence[3, k20] > 0.95
    others = np.delete(c.coherence[3], np.arange(k20 - 3, k20 + 4))
    assert np.median(others) < 0.1
    assert c.coherence[0, k20] < 0.2                      # 1–2 share nothing
    assert abs(abs(c.phase[3, k20]) - 0.8) < 0.1          # the phase shift of ch3
    # per pair (default): band means
    assert t.columns == ["pair", "channel_a", "channel_b", "band", "f_lo", "f_hi", "coherence"]
    assert len(t.df) == 6 * 6 and list(t.df["pair"][:6]) == ["1–2"] * 6
    assert list(rows_of(t, pair="2–3")[["channel_a", "channel_b"]].iloc[0]) == [2, 3]
    beta = rows_of(t, band="Beta").set_index("pair")["coherence"]
    assert beta.idxmax() == "2–3" and beta["2–3"] > 3 * beta.drop("2–3").max()
    # per frequency: the curves themselves, the same numbers as scipy
    t = run(COH, {"in": x}, segment=1.0, rows="per frequency", imaginary=True)
    assert t.columns == ["pair", "channel_a", "channel_b", "freq_hz", "coherence", "phase_rad", "imag_coherence"]
    assert len(t.df) == 6 * len(f)
    r = rows_of(t, pair="2–3")
    np.testing.assert_allclose(r["freq_hz"], f)
    np.testing.assert_allclose(r["coherence"], ref, atol=1e-5)
    assert r.iloc[k20]["coherence"] > 0.95 and abs(abs(r.iloc[k20]["phase_rad"]) - 0.8) < 0.1


def test_coherence_pairs_modes_and_imaginary():
    x = tones()
    assert plot_of(run(COH, {"in": x}, pair_mode="One channel vs others", reference="2")).pairs == \
        ["2–1", "2–3", "2–4"]
    c = plot_of(run(COH, {"in": x}, pair_mode="One channel vs others", reference="3", channels="1, 2"))
    assert c.pairs == ["3–1", "3–2"]
    expect_error(lambda: run(COH, {"in": x}, pair_mode="One channel vs others"), "reference")
    t = run(COH, {"in": x}, pair_mode="Chosen pairs", pairs="2–3, 1–4", imaginary=True)
    assert plot_of(t).pairs == ["2–3", "1–4"] and "imag_coherence" in t.columns
    expect_error(lambda: run(COH, {"in": x}, pair_mode="Chosen pairs"), "tick")
    expect_error(lambda: run(COH, {"in": x}, pair_mode="Chosen pairs", pairs="1–9"), "unknown pair")
    expect_error(lambda: run(COH, {"in": x}, channels="1"), "no channel pairs")
    # zero-lag mixing: coherence high but imaginary coherence ≈ 0; a phase lag shows in the imaginary part
    rng = np.random.default_rng(1)
    s = rng.normal(size=int(FS * 30))
    mix = sig(np.stack([s + 0.3 * rng.normal(size=len(s)), s + 0.3 * rng.normal(size=len(s)),
                        np.roll(s, 5) + 0.3 * rng.normal(size=len(s))]))
    c = plot_of(run(COH, {"in": mix}, channels="1, 2, 3"))
    band = (c.freqs > 20) & (c.freqs < 80)
    assert c.coherence[0, band].mean() > 0.8 and np.abs(c.imag[0, band]).mean() < 0.05
    assert np.abs(c.imag[1, band]).mean() > 0.3
    # pair picker: every pair of the ticked channels
    pick = PROCESSORS[COH].params_cls.__dataclass_fields__["pairs"].metadata["pick"]
    p = PROCESSORS[COH].params_cls(channels="1, 2, 4")
    assert [v for v, _ in pick.choices({"in": x}, p)] == ["1–2", "1–4", "2–4"]


def test_coherence_respects_artifacts():
    x = tones(seconds=30.0)
    dirty = x.derive(x.data.copy())
    burst = 500 * np.random.default_rng(5).normal(size=3000)
    dirty.data[:, 10000:13000] += burst                     # the same artifact on every channel
    k = 60  # 60 Hz: nothing shared there except the artifact
    assert plot_of(run(COH, {"in": dirty}, channels="1, 4")).coherence[0, k] > 0.5
    y = annotate(dirty, intervals=[[10.0, 13.0]], channels=[3])
    with collect() as w:
        c = plot_of(run(COH, {"in": y}))
    assert "3" not in "".join(c.pairs) and any("bad channel" in m for m in w.messages)
    assert c.coherence[c.pairs.index("1–4"), k] < 0.3
    with collect() as w:
        run(COH, {"in": x}, segment=10.0)
    assert any("biased" in m for m in w.messages)        # 3 windows only


# --- Cross-correlation ----------------------------------------------------------------------------------------
def direct_xcorr(a, b, lag):
    a = a - a.mean()
    b = b - b.mean()
    full = np.correlate(b, a, mode="full")                  # index n-1 = lag 0; out[k] = Σ a[t] b[t + k-(n-1)]
    n = len(a)
    return full[n - 1 - lag:n + lag] / np.sqrt((a * a).sum() * (b * b).sum())


def test_cross_correlation_delay_and_exact_values():
    rng = np.random.default_rng(2)
    s = signal.lfilter([1], [1, -0.8], rng.normal(size=int(FS * 20)))
    d = np.stack([s, np.roll(s, 12) + 0.2 * rng.normal(size=len(s)), rng.normal(size=len(s))])
    x = sig(d)
    t = run(XC, {"in": x}, max_lag_ms=50.0)
    xc = plot_of(t)
    assert xc.pairs == ["1–2", "1–3", "2–3"]
    assert len(xc.lags) == 101 and abs(xc.lags[0] + 0.05) < 1e-12
    assert t.columns == ["pair", "channel_a", "channel_b", "peak_r", "peak_lag_ms", "r_zero_lag"]
    row = rows_of(t, pair="1–2").iloc[0]
    assert row["peak_lag_ms"] == 12.0 and row["peak_r"] > 0.9
    assert abs(rows_of(t, pair="1–3").iloc[0]["peak_r"]) < 0.1
    direct = direct_xcorr(x.data[0].astype(float), x.data[1].astype(float), 50)
    np.testing.assert_allclose(xc.r[0], direct, atol=2e-5)
    assert np.isclose(row["r_zero_lag"], direct[50], atol=2e-5)
    # per lag: the curves themselves
    t = run(XC, {"in": x}, max_lag_ms=50.0, rows="per lag")
    assert t.columns == ["pair", "channel_a", "channel_b", "lag_ms", "r"] and len(t.df) == 3 * 101
    r = rows_of(t, pair="1–2")
    np.testing.assert_allclose(r["lag_ms"], np.arange(-50, 51))
    np.testing.assert_allclose(r["r"], direct, atol=2e-5)
    assert r.set_index("lag_ms")["r"].idxmax() == 12.0
    # B before A: negative lag; reference mode orders the pair reference first
    t = run(XC, {"in": x}, max_lag_ms=50.0, pair_mode="One channel vs others", reference="2")
    assert rows_of(t, pair="2–1").iloc[0]["peak_lag_ms"] == -12.0
    # most negative r of an inverted copy
    inv = sig(np.stack([s, -np.roll(s, 3)]))
    t = run(XC, {"in": inv}, max_lag_ms=20.0, peak="Most negative r")
    assert t.df["peak_lag_ms"].iloc[0] == 3.0 and t.df["peak_r"].iloc[0] < -0.99
    assert np.allclose(plot_of(t).peak(0), (t.df["peak_r"].iloc[0], 0.003), atol=1e-6)


def test_cross_correlation_chunks_downsampling_and_artifacts():
    import nims.analysis.spectral.cross_correlation as XCA
    rng = np.random.default_rng(3)
    s = signal.lfilter([1], [1, -0.9], rng.normal(size=int(FS * 30)))
    x = sig(np.stack([s, np.roll(s, 20)]))
    whole = plot_of(run(XC, {"in": x}, max_lag_ms=40.0)).r
    old = XCA.MIN_CHUNK
    XCA.MIN_CHUNK = 500                                     # many small chunks: same answer
    try:
        chunked = plot_of(run(XC, {"in": x}, max_lag_ms=40.0)).r
    finally:
        XCA.MIN_CHUNK = old
    np.testing.assert_allclose(chunked, whole, atol=1e-5)
    t = run(XC, {"in": x}, max_lag_ms=40.0, downsample_hz=250.0)
    assert plot_of(t).fs == 250.0 and len(plot_of(t).lags) == 21
    assert t.df["peak_lag_ms"].iloc[0] == 20.0
    # an artifact shared by both channels at lag 0 pulls the peak there unless it is marked bad
    rng = np.random.default_rng(4)
    a, b = rng.normal(size=int(FS * 20)), rng.normal(size=int(FS * 20))
    b = 0.5 * b + np.roll(a, 8)
    burst = 300 * rng.normal(size=1000)
    d = np.stack([a, b])
    d[:, 4000:5000] += burst
    dirty = sig(d)
    assert run(XC, {"in": dirty}, max_lag_ms=30.0).df["peak_lag_ms"].iloc[0] == 0.0
    t = run(XC, {"in": annotate(dirty, intervals=[[3.99, 5.01]])}, max_lag_ms=30.0).df
    assert t["peak_lag_ms"].iloc[0] == 8.0 and t["peak_r"].iloc[0] > 0.8
    lines = dict(PROCESSORS[XC].describe(PROCESSORS[XC].params_cls(downsample_hz=500.0)))
    assert lines["lags"] == "±100 ms, at 500 Hz"


def test_one_table_port_and_old_settings_load():
    for name in (COH, XC):
        assert list(PROCESSORS[name].outputs) == ["table"]
    # settings saved before "Table rows" existed still load (rows: the old per-pair table)
    n = M.ProcessorNode(COH, {"segment": 0.5, "imaginary": True, "pair_mode": "All pairs"})
    assert n.params.rows.startswith("per pair") and n.params.segment == 0.5
    n = M.ProcessorNode(XC, {"max_lag_ms": 20.0, "peak": "Largest positive r"})
    assert n.params.rows.startswith("per pair") and n.params.peak == "Largest positive r"


# --- block windows ------------------------------------------------------------------------------------------------
def _window():
    w = MainWindow()
    w.resize(1200, 800)
    w.show()
    return w


def _close(w, *windows):
    for x in windows:
        x.close()
    w.dirty = False
    w.live.wait(5000)
    w.close()
    pump(timeout=0.05)


def _curves(plot):
    return [c for c in plot.plotItem.listDataItems() if c.xData is not None and len(c.xData) > 1]


def test_coherence_window_draws_follows_settings_and_exports():
    from nims.gui.figures import find_plots, save_figure
    w = _window()
    win = None
    try:
        d = w.graph.add_node(M.DataNode())
        d.data = tones(seconds=10.0)
        node = w.add_processor(COH, QPointF(250, 0))
        w.graph.connect(d, "out", node, "in")
        w.on_double_click(node)
        win = w._viewer_windows[node.id]
        assert type(win).__name__ == "CoherenceWindow"
        assert pump(lambda: win.has_inputs and win.view is not None, 10)
        # the settings form is there, with its conditional rows
        assert not win.row_visible("pairs") and win.row_visible("delta_lo")
        assert [win.pair_combo.itemText(i) for i in range(win.pair_combo.count())][:2] == ["1–2", "1–3"]
        curve = _curves(win.plot)[-1]
        assert len(curve.xData) == 501                         # 1 s window: 0 … 500 Hz in 1 Hz steps
        assert "1 Hz" in win.info.text()
        win.pair_combo.setCurrentText("2–3")
        k20 = int(np.argmin(np.abs(curve.xData - 20)))
        assert _curves(win.plot)[-1].yData[k20] > 0.9
        # display choices: phase / imaginary, mean of all pairs, bands
        win.show_combo.setCurrentText("Phase")
        assert abs(abs(_curves(win.plot)[-1].yData[k20]) - 0.8) < 0.15
        win.mean_box.setChecked(True)
        assert len(_curves(win.plot)) == 2
        win.bands_box.setChecked(True)
        win.show_combo.setCurrentText("Coherence")
        # a block setting changed in the window recomputes the block and the plot follows (pair kept)
        draws = win.draws
        win.set_field("segment", 0.5)
        assert pump(lambda: win.draws > draws and len(_curves(win.plot)[-1].xData) == 251, 10)
        assert win.pair_combo.currentText() == "2–3" and "2 Hz" in win.info.text()
        win.set_field("rows", "per frequency")
        assert pump(lambda: "freq_hz" in win.result_text(), 10), win.result_text()
        # a failing setting: the reason on the left, the plot empties
        win.set_field("pair_mode", "Chosen pairs")
        assert pump(lambda: "tick the channel pairs" in win.result_text(), 10)
        assert not _curves(win.plot)
        assert win.row_visible("pairs") and not win.row_visible("reference")
        win.set_field("pairs", ["1–4", "2–3"])
        win.set_field("alpha", False)
        assert not win.row_visible("alpha_lo") and node.params.pairs == "1–4, 2–3"
        assert pump(lambda: win.pair_combo.count() == 2 and bool(_curves(win.plot)), 10)
        assert win.pair_combo.currentText() == "2–3"
        # Export figure… finds the plot
        assert win.export_button.isVisible()
        plots = find_plots(win)
        assert len(plots) == 1
        with tempfile.TemporaryDirectory() as tmp:
            png = save_figure(win, os.path.join(tmp, "coh.png"), 0)
            assert os.path.getsize(png) > 1000
        from nims.gui.figures.extract import extract
        assert extract(plots[0][1]).of  # the Pro editor can redraw it
    finally:
        _close(w, *([win] if win else []))


def test_cross_correlation_window_draws_peak_and_follows_settings():
    from nims.gui.figures import find_plots
    rng = np.random.default_rng(2)
    s = signal.lfilter([1], [1, -0.8], rng.normal(size=int(FS * 10)))
    w = _window()
    win = None
    try:
        d = w.graph.add_node(M.DataNode())
        d.data = sig(np.stack([s, np.roll(s, 12), rng.normal(size=len(s))]))
        node = w.add_processor(XC, QPointF(250, 0))
        w.graph.connect(d, "out", node, "in")
        w.on_double_click(node)
        win = w._viewer_windows[node.id]
        assert type(win).__name__ == "CrossCorrelationWindow"
        assert pump(lambda: win.view is not None, 10)
        curves = _curves(win.plot)
        assert len(curves) == 1 and curves[0].xData[0] == -100.0 and curves[0].xData[-1] == 100.0
        assert "+12 ms" in win.info.text()
        peak = [c for c in win.plot.plotItem.listDataItems() if c.xData is not None and len(c.xData) == 1]
        assert peak and peak[0].xData[0] == 12.0
        win.pair_combo.setCurrentIndex(2)
        assert win.pair_combo.currentText() == "2–3" and "+12 ms" not in win.info.text()
        draws = win.draws
        win.set_field("max_lag_ms", 30.0)
        assert pump(lambda: win.draws > draws and _curves(win.plot)[0].xData[-1] == 30.0, 10)
        assert win.pair_combo.currentText() == "2–3"
        win.set_field("rows", "per lag")
        assert pump(lambda: "lag_ms" in win.result_text(), 10), win.result_text()
        assert len(find_plots(win)) == 1 and win.export_button.isVisible()
    finally:
        _close(w, *([win] if win else []))
