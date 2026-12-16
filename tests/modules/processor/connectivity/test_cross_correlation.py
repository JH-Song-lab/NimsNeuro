"""Cross-correlation block: a delayed copy's lag, exact values, chunks, downsampling, artifacts, its window."""
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import numpy as np
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QApplication
from scipy import signal

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.datatype import SignalData, TableData
from nims.framework.datatype.annotations import annotate
from nims.framework.graph import model as M
from nims.framework.core.block_plot import plot_of

APP = QApplication.instance() or QApplication([])
load_plugins()

from nims.framework.gui.main_window import MainWindow  # noqa: E402  (needs the QApplication)

FS = 1000.0
COH, XC = "Coherence", "Cross-correlation"


def run(name, inputs, **params):
    spec = PROCESSORS[name]
    out = spec.run(spec.params_cls(**params), inputs)
    assert list(out) == ["table"] and isinstance(out["table"], TableData)
    return out["table"]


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


def rows_of(table: TableData, **match):
    df = table.df
    for k, v in match.items():
        df = df[df[k].astype(str) == str(v)]
    return df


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
    import nims.modlib.internal.spectral.cross_correlation as XCA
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


def test_cross_correlation_window_draws_peak_and_follows_settings():
    from nims.framework.gui.figures import find_plots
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
