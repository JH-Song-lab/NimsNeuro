"""Spectral analysis "bands" output (the former Band power table block): known answers, band choice and
edges, absolute / dB / relative power and its total, the integration rule, artifacts, old workspaces,
and the window's "Band power" box (offscreen GUI)."""
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import numpy as np
from scipy import integrate, signal

from nims.core import load_plugins
from nims.core.params import from_dict, is_view_only, result_dict, to_dict
from nims.core.registry import PROCESSORS
from nims.core.warnings import collect
from nims.data import SignalData, TableData
from nims.data.annotations import annotate
from nims.graph.model import DataNode, ProcessorNode

load_plugins()
FS = 1000.0
SV = "Spectral analysis"


def run(x, **params):
    spec = PROCESSORS[SV]
    return spec.run(spec.params_cls(**params), {"in": x, "raw": None})


def bands(x, **params) -> TableData:
    return run(x, **params)["bands"]


def sig(data, channels=None, **kw):
    data = np.asarray(data, np.float32)
    return SignalData(data=data, fs=FS, channels=channels or list(range(1, len(data) + 1)), **kw)


def tones(seconds=30.0, seed=0):
    """ch1: noise + 10 Hz (amplitude 5); ch2, ch3: noise + 20 Hz; ch4: noise."""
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


NO_STANDARD = dict(delta=False, theta=False, alpha=False, beta=False, gamma=False, high_gamma=False)


# --- the table ------------------------------------------------------------------------------------------------
def test_bands_output_sine_is_in_alpha():
    assert set(PROCESSORS[SV].outputs) == {"psd", "spectrogram", "bands"}
    assert PROCESSORS[SV].outputs["bands"] is TableData and PROCESSORS[SV].category == "Spectral"
    x = tones()
    t = bands(x)
    assert t.columns == ["channel", "band", "f_lo", "f_hi", "power", "relative"]
    assert len(t.df) == 4 * 6 and list(t.df["band"][:6]) == ["Delta", "Theta", "Alpha", "Beta", "Gamma", "High Gamma"]
    ch1 = rows_of(t, channel=1)
    assert ch1.loc[ch1["power"].idxmax(), "band"] == "Alpha"
    assert ch1.loc[ch1["relative"].idxmax(), "band"] == "Alpha" and ch1["relative"].max() > 0.9
    for ch in (1, 2, 3, 4):                                 # default total: the bands added up
        assert abs(rows_of(t, channel=ch)["relative"].sum() - 1.0) < 1e-9
    ch2 = rows_of(t, channel=2)
    assert ch2.loc[ch2["power"].idxmax(), "band"] == "Beta"
    # alpha power of a 5-amplitude sine = A² / 2 (trapezoid rule)
    assert abs(float(rows_of(t, channel=1, band="Alpha")["power"].iloc[0]) - 12.5) < 0.2
    # made from the "psd" output: the same PSD, same segment
    out = run(x, segment=4.0)
    psd = out["psd"]
    i = (psd.freqs >= 8) & (psd.freqs <= 13)
    np.testing.assert_allclose(float(rows_of(out["bands"], channel=1, band="Alpha")["power"].iloc[0]),
                               float(np.trapezoid(psd.psd[0][i].astype(np.float64), x=psd.freqs[i])), rtol=1e-12)
    assert out["bands"].history[-2] == psd.history[-1] and out["bands"].history[-1]["op"] == "Band power"


def test_bands_options_and_columns():
    x = tones()
    t = bands(x, db=True, relative=False)
    assert t.columns == ["channel", "band", "f_lo", "f_hi", "power", "power_db"]
    np.testing.assert_allclose(t.df["power_db"], 10 * np.log10(t.df["power"]))
    t = bands(x, absolute=False, relative_to="Whole spectrum")
    assert t.columns == ["channel", "band", "f_lo", "f_hi", "relative"]
    assert rows_of(t, channel=1)["relative"].sum() < 1.0  # the rest of the spectrum counts too
    whole = bands(x, relative_to="Whole spectrum")
    own = bands(x, relative_to="Range of my own", total_lo=0.0, total_hi=500.0)
    np.testing.assert_allclose(own.df["relative"], whole.df["relative"], rtol=1e-9)
    narrow = bands(x, relative_to="Range of my own", total_lo=8.0, total_hi=13.0)
    assert abs(float(rows_of(narrow, channel=1, band="Alpha")["relative"].iloc[0]) - 1.0) < 1e-9
    # "average": one row "mean" per band, named
    t = bands(x, average=True)
    assert set(t.df["channel"]) == {"mean"} and len(t.df) == 6
    assert t.columns[:2] == ["channel", "name"] and t.df["name"].iloc[0] == "mean of 4 ch"
    # edited edges and a custom band
    t = bands(x, delta=False, theta=False, beta=False, gamma=False, high_gamma=False,
              alpha_lo=9.0, alpha_hi=11.0, custom1=True, custom1_name="Twenty", custom1_lo=18.0, custom1_hi=22.0)
    assert list(t.df["band"].unique()) == ["Alpha", "Twenty"]
    assert rows_of(t, channel=1, band="Alpha")["f_lo"].iloc[0] == 9.0
    assert rows_of(t, channel=2, band="Twenty")["relative"].iloc[0] > 0.9
    t = bands(x, **NO_STANDARD, custom2=True, custom2_name="  ")
    assert list(t.df["band"].unique()) == ["Custom 2"] and t.df["f_lo"].iloc[0] == 11.0


def test_unusable_band_settings_warn_but_keep_the_viewer_working():
    x = tones(seconds=10.0)
    with collect() as w:
        out = run(x, alpha_lo=13.0, alpha_hi=8.0)
    assert "Alpha" not in set(out["bands"].df["band"]) and len(out["bands"].df) == 4 * 5
    assert any("Alpha" in m and "must be above" in m for m in w.messages)
    assert out["psd"].psd.shape[0] == 4 and out["spectrogram"] is not None
    with collect() as w:
        t = bands(x, **NO_STANDARD)
    assert t.n_rows == 0 and any("at least one" in m for m in w.messages)
    with collect() as w:
        t = bands(x, absolute=False, relative=False)
    assert t.columns == ["channel", "band", "f_lo", "f_hi"] and any("Absolute" in m for m in w.messages)
    with collect() as w:
        t = bands(x, relative_to="Range of my own", total_lo=20.0, total_hi=10.0)
    assert t.df["relative"].isna().all() and any("Total to" in m for m in w.messages)
    with collect() as w:
        bands(x, **NO_STANDARD, custom1=True, custom1_lo=600.0, custom1_hi=700.0)
    assert any("no power for Custom 1" in m for m in w.messages)


def test_bands_integration_trapezoid_or_legacy_simpson():
    from nims.analysis.spectral.band_power import SIMPSON, TRAPEZOID, band_power
    t = np.arange(0, 60, 1 / FS)
    f, p = signal.welch(5 * np.sin(2 * np.pi * 10 * t), FS, nperseg=2000)
    assert abs(band_power(f, p, 8, 13) - 12.5) < 0.01                       # default: exact
    i = (f >= 8) & (f <= 13)
    assert band_power(f, p, 8, 13, SIMPSON) == float(integrate.simpson(p[i], x=f[i]))   # the legacy number
    assert abs(band_power(f, p, 8, 13, SIMPSON) - 12.5) > 1.0
    x = tones()
    assert PROCESSORS[SV].params_cls().band_integration == TRAPEZOID
    trap = bands(x)
    simp = bands(x, band_integration=SIMPSON)
    a = float(rows_of(trap, channel=1, band="Alpha")["power"].iloc[0])
    b = float(rows_of(simp, channel=1, band="Alpha")["power"].iloc[0])
    assert a != b and abs(a - 12.5) < 0.2
    assert trap.history[-1]["integration"] == TRAPEZOID and simp.history[-1]["integration"] == SIMPSON
    assert bands(x) is trap                                    # memoised per PSD and band settings


def test_bands_respect_artifacts():
    x = tones(seconds=20.0)
    dirty = x.derive(x.data.copy())
    dirty.data[:, 5000:7000] += 2000 * np.sign(np.sin(np.arange(2000) * 0.37))  # broadband artifact 5–7 s
    clean = bands(x, segment=2.0)
    raw = bands(dirty, segment=2.0)
    y = annotate(dirty, intervals=[[5.0, 7.0]], channels=[4])
    with collect() as w:
        marked = bands(y, segment=2.0)
    assert 4 not in set(marked.df["channel"]) and any("bad channel" in m for m in w.messages)
    g = lambda t: float(rows_of(t, channel=2, band="Gamma")["power"].iloc[0])  # noqa: E731
    assert g(raw) > 50 * g(clean)
    assert g(marked) < 2 * g(clean)
    avg = bands(y, segment=2.0, average=True)
    assert avg.df["name"].iloc[0] == "mean of 3 ch"


def test_old_workspace_params_load():
    cls = PROCESSORS[SV].params_cls
    old = {"psd_source": "Filtered data", "segment": 2.0, "average": False, "spec_source": "Filtered data",
           "window": 256, "overlap": 50.0, "channel": "", "f_min": 0.0, "f_max": 2000.0, "colormap": "viridis",
           "band_integration": "Simpson (legacy)"}
    p = from_dict(cls, old)
    assert p.band_integration == "Simpson (legacy)" and p.alpha and p.alpha_lo == 8.0 and p.relative
    assert not p.custom1 and p.relative_to == "Sum of the bands"
    x = tones(seconds=10.0)
    t = PROCESSORS[SV].run(p, {"in": x, "raw": None})["bands"]
    assert t.history[-1]["integration"] == "Simpson (legacy)" and len(t.df) == 4 * 6
    assert from_dict(cls, {"window": 512}).band_integration == "Trapezoid"
    # the rule now decides the table: a result setting (downstream blocks follow it)
    assert not is_view_only(p, "band_integration") and "band_integration" in result_dict(p)
    assert not is_view_only(p, "alpha_lo") and is_view_only(p, "colormap")
    # every band setting is hidden on the block face (edited in the window's Band power box)
    fields = cls.__dataclass_fields__
    for name in ("alpha", "alpha_lo", "custom1_name", "absolute", "db", "relative", "relative_to", "total_lo",
                 "band_integration"):
        assert fields[name].metadata.get("hidden"), name
    assert from_dict(cls, to_dict(p)) == p


def test_bands_table_saves_and_loads():
    import tempfile
    from nims.data import DataObject
    t = bands(tones(seconds=10.0), db=True, average=True)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "bands.npz")
        t.save(path)
        back = DataObject.load(path)
    assert isinstance(back, TableData) and back.columns == t.columns
    np.testing.assert_allclose(back.df["power"], t.df["power"])
    assert list(back.df["band"]) == list(t.df["band"])


# --- the window -----------------------------------------------------------------------------------------------
def _pump(app, cond, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    app.processEvents()
    return cond()


def test_window_band_box_edits_table_and_bars():
    from PySide6.QtWidgets import QApplication
    from nims.gui.main_window.window import MainWindow
    app = QApplication.instance() or QApplication([])
    mw = MainWindow()
    g = mw.graph
    d = g.add_node(DataNode())
    d.data = annotate(tones(seconds=10.0), channels=[3])
    node = g.add_node(ProcessorNode(SV, {"segment": 2.0}))
    g.connect(d, "out", node, "in")
    w = mw.open_viewer(node)
    try:
        table = lambda: w.last_result["outputs"]["bands"]  # noqa: E731
        bars = lambda: len(w.band_plot.plotItem.items)     # noqa: E731
        assert _pump(app, lambda: w.last_result is not None and "bands" in w.last_result["outputs"]), \
            w._status.text()
        assert bars() == 6 and set(table().df["channel"]) == {1, 2, 4}   # bad channel 3 skipped
        assert not w.band_lo["custom1"].isEnabled() and not w._band_form.isRowVisible(w.total_lo)
        # untick a band: params → recompute → table and bars both lose it
        first = table()
        w.band_on["gamma"].setChecked(False)
        assert node.params.gamma is False and not w.band_lo["gamma"].isEnabled()
        assert _pump(app, lambda: table() is not first)
        assert "Gamma" not in set(table().df["band"]) and bars() == 5
        # a custom band with a name and edges
        w.band_on["custom1"].setChecked(True)
        w.band_name["custom1"].setText("Spindle")
        w.band_name["custom1"].editingFinished.emit()
        w.band_lo["custom1"].setValue(11.0)
        w.band_hi["custom1"].setValue(16.0)
        assert node.params.custom1_name == "Spindle" and node.params.custom1_hi == 16.0
        assert _pump(app, lambda: "Spindle" in set(table().df["band"]) and bars() == 6)
        assert rows_of(table(), band="Spindle")["f_lo"].iloc[0] == 11.0
        legend = [lab.text for _, lab in w.band_plot.plotItem.legend.items]
        assert any(t.startswith("Spindle (") for t in legend)
        # edited edge: bars and table agree for the shown channel
        w.band_hi["alpha"].setValue(12.0)
        assert _pump(app, lambda: rows_of(table(), band="Alpha")["f_hi"].iloc[0] == 12.0)
        ch = w._current_channel()
        alpha = float(rows_of(table(), channel=ch, band="Alpha")["power"].iloc[0])
        assert any(t == f"Alpha ({alpha:.1f})" for t in [lab.text for _, lab in w.band_plot.plotItem.legend.items])
        # power options and the total range
        w.db.setChecked(True)
        w.relative_to.setCurrentText("Range of my own")
        assert w._band_form.isRowVisible(w.total_lo)
        w.total_lo.setValue(1.0)
        assert _pump(app, lambda: "power_db" in table().columns and table().history[-1]["total_lo"] == 1.0)
        # the integration rule is a result setting now: the table follows
        w.integration.setCurrentText("Simpson (legacy)")
        assert node.params.band_integration == "Simpson (legacy)"
        assert _pump(app, lambda: table().history[-1]["integration"] == "Simpson (legacy)")
        # settings changed elsewhere (undo, file load) come back into the box
        node.set_params(PROCESSORS[SV].params_cls(segment=2.0, theta=False))
        assert _pump(app, lambda: not w.band_on["theta"].isChecked() and w.band_on["gamma"].isChecked())
        assert _pump(app, lambda: "Theta" not in set(table().df["band"]) and bars() == 5)
    finally:
        w.close()
        mw.live.wait(5000)
        mw.dirty = False
        mw.close()
