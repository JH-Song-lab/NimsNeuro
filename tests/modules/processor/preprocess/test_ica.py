"""FastICA artifact removal: automatic (reference channel, ICLabel, electrode rules) and manual removal, and its
window (components, ICLabel column)."""
import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.warnings import collect
from nims.framework.datatype import EventData, SignalData

load_plugins()
FS = 1000.0


def run(name, inputs, **params):
    spec = PROCESSORS[name]
    with collect() as w:
        out = spec.run(spec.params_cls(**params), inputs)
    return out, w.messages


def expect_error(fn, *fragments):
    try:
        fn()
    except ValueError as e:
        for f in fragments:
            assert f in str(e), (f, str(e))
        return
    raise AssertionError("ValueError expected")


# --- ICA --------------------------------------------------------------------------------------------
def _ica_mixture():
    n = 20000
    rng = np.random.default_rng(3)
    t = np.arange(n) / FS
    s1 = np.sin(2 * np.pi * 7 * t)
    s2 = ((t * 3) % 1) - 0.5
    s3 = rng.laplace(size=n) * 0.5
    blink = np.zeros(n)
    for c in rng.integers(500, n - 500, 15):
        blink[c - 150:c + 150] += np.hanning(300) * 8
    A = rng.normal(size=(4, 4))
    brain = A[:, :3] @ np.vstack([s1, s2, s3])
    data = brain + A[:, 3:] @ blink[None, :]
    eog = blink + 0.2 * rng.normal(size=n)
    x = SignalData(data=np.vstack([data, eog]), fs=FS, channels=[1, 2, 3, 4, 5],
                   channel_names=["", "", "", "", "EOG"], bad_channels=[5])
    return x, brain, blink


def test_ica_auto_removal_with_reference_channel():
    x, brain, blink = _ica_mixture()
    out, _ = run("FastICA artifact removal", {"in": x}, ref_channel="eog", threshold=0.7)
    y = out["out"].data
    assert len(out["out"].history[-1]["removed"]) == 1
    for i in range(4):
        assert abs(np.corrcoef(y[i], blink)[0, 1]) < 0.05
        err = (y[i] - y[i].mean()) - (brain[i] - brain[i].mean())       # the artifact's mean stays (DC)
        assert np.sqrt(np.mean(err ** 2)) < 0.1 * (x.data[i] - brain[i]).std()
    assert np.array_equal(y[4], x.data[4].astype(np.float32))            # bad channel untouched
    src = out["sources"]
    assert src.channels == [1, 2, 3, 4] and src.channel_names == ["IC1", "IC2", "IC3", "IC4"]
    assert np.allclose(src.data.std(axis=1), 1.0, atol=0.05)
    again, _ = run("FastICA artifact removal", {"in": x}, ref_channel="5", threshold=0.7)
    assert np.array_equal(again["out"].data, y)                           # deterministic


def test_ica_manual_removal_and_errors():
    x, brain, blink = _ica_mixture()
    out, warns = run("FastICA artifact removal", {"in": x})
    assert np.allclose(out["out"].data, x.data, atol=1e-5) and any("No component" in w for w in warns)
    r = [abs(np.corrcoef(out["sources"].data[j], blink)[0, 1]) for j in range(4)]
    k = int(np.argmax(r)) + 1
    manual, _ = run("FastICA artifact removal", {"in": x}, remove=str(k))
    assert abs(np.corrcoef(manual["out"].data[0], blink)[0, 1]) < 0.05
    expect_error(lambda: run("FastICA artifact removal", {"in": x}, remove="9"), "not in 1..4")
    expect_error(lambda: run("FastICA artifact removal", {"in": x}, remove="1, x"), '"x"')
    expect_error(lambda: run("FastICA artifact removal", {"in": x}, ref_channel="ECG"), '"ECG" not found')



def test_ticking_another_component_does_not_fit_again():
    """The fit is remembered per input, samples learned from and fit settings: another "remove" reuses it (same result
    as a fresh fit, its warnings said again); another input, max_iter or set of samples (even the same bad interval
    after the start time moved) fits anew."""
    from nims.modlib.internal.preprocess import ica_common
    x, _, _ = _ica_mixture()
    ica_common.FITS.clear()
    calls = []
    real = ica_common.run_ica

    def counting(p, x, fit, *a, **kw):
        return real(p, x, lambda X, k: (calls.append(k), fit(X, k))[1], *a, **kw)

    ica_common.run_ica = counting
    try:
        first, w1 = run("FastICA artifact removal", {"in": x}, remove="1", max_iter=3)
        again, w2 = run("FastICA artifact removal", {"in": x}, remove="2", max_iter=3)
        assert len(calls) == 1 and w1 == w2 and any("converge" in m for m in w1), (calls, w1)
        ica_common.FITS.clear()
        fresh, _ = run("FastICA artifact removal", {"in": x}, remove="2", max_iter=3)
        np.testing.assert_array_equal(np.asarray(again["out"].data), np.asarray(fresh["out"].data))
        run("FastICA artifact removal", {"in": x}, remove="2", max_iter=4)
        run("FastICA artifact removal", {"in": x.derive(np.array(x.data, copy=True))}, remove="2", max_iter=4)
        assert len(calls) == 4
        # the same data and bad interval (in seconds) after Set start time: other samples left out, so fit anew
        import dataclasses
        from nims.framework.datatype.annotations import annotate
        run("FastICA artifact removal", {"in": annotate(x, intervals=[[6.0, 7.0]])}, max_iter=4)
        moved = annotate(dataclasses.replace(x, t0=5.0), intervals=[[6.0, 7.0]])
        got, _ = run("FastICA artifact removal", {"in": moved}, remove="1", max_iter=4)
        assert len(calls) == 6
        ica_common.FITS.clear()
        fresh, _ = run("FastICA artifact removal", {"in": moved}, remove="1", max_iter=4)
        np.testing.assert_array_equal(np.asarray(got["out"].data), np.asarray(fresh["out"].data))
    finally:
        ica_common.run_ica = real

def _eeg_with_blinks(dur=60.0, seed=0):
    """20 scalp channels (10-20 names, common average): frontal blinks, occipital alpha, background."""
    import mne
    names = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8", "P7", "P3", "Pz", "P4",
             "P8", "O1", "Oz", "O2"]
    from nims.modlib.internal.preprocess.iclabel import _montage_name
    pos = mne.channels.make_standard_montage(_montage_name()).get_positions()["ch_pos"]
    P = np.array([pos[n] for n in names])
    fs = 250.0
    n = int(fs * dur)
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs

    def topo(c):
        return np.exp(-(np.linalg.norm(P - c, axis=1) / 0.06) ** 2)

    def pink():
        w = np.fft.rfft(rng.normal(size=n))
        w[1:] /= np.sqrt(np.fft.rfftfreq(n, 1 / fs)[1:])
        return np.fft.irfft(w, n)

    blink = np.zeros(n)
    for c in rng.integers(100, n - 100, int(40 * dur / 60)):
        blink[c - 50:c + 50] += np.hanning(100) * 100
    alpha = 10 * np.sin(2 * np.pi * 10 * t) * (1 + 0.5 * np.sin(2 * np.pi * 0.1 * t))
    X = (np.outer(topo((pos["Fp1"] + pos["Fp2"]) / 2), blink) + np.outer(topo(pos["Oz"]), alpha)
         + sum(np.outer(rng.normal(size=20), pink() * 5) for _ in range(17)))
    X -= X.mean(axis=0)
    return SignalData(data=X.astype(np.float32), fs=fs, channels=list(range(1, 21)), channel_names=names), blink


def test_ica_iclabel_removes_eye_components():
    try:
        import mne_icalabel  # noqa: F401  (optional package)
    except ImportError:
        print("    skipped: mne-icalabel not installed")
        return
    spec = PROCESSORS["FastICA artifact removal"]
    assert "labels" not in spec.outputs_for(spec.params_cls()) and "labels" in spec.outputs_for(
        spec.params_cls(classify="ICLabel (scalp EEG)"))
    x, blink = _eeg_with_blinks()
    out, _ = run("FastICA artifact removal", {"in": x}, n_components=19, classify="ICLabel (scalp EEG)", iclabel_remove="Eye")
    df = out["labels"].df
    assert list(df.columns[:3]) == ["component", "label", "probability"] and len(df) == 19
    eye = df[df.label == "Eye"]
    assert len(eye) == 1 and eye.probability.iloc[0] > 0.9 and eye.removed.iloc[0]
    assert (df.label == "Brain").any() and df.removed.sum() == 1
    assert out["out"].history[-1]["removed"] == [eye.component.iloc[0]]
    assert abs(np.corrcoef(out["out"].data[0], blink)[0, 1]) < 0.1 < abs(np.corrcoef(x.data[0], blink)[0, 1])
    short, _ = _eeg_with_blinks(dur=10.0)  # nothing chosen / no 10-20 names: a short signal is enough
    only, _ = run("FastICA artifact removal", {"in": short}, n_components=19, classify="ICLabel (scalp EEG)", iclabel_remove="")
    assert not only["labels"].df.removed.any() and np.allclose(only["out"].data, short.data, atol=1e-3)
    numbered = SignalData(data=short.data, fs=short.fs, channels=list(range(1, 21)))
    expect_error(lambda: run("FastICA artifact removal", {"in": numbered}, classify="ICLabel (scalp EEG)"), "10-20 system", "1, 2, 3")


def _stn_mesh(fs=10000.0, dur=20.0, seed=0):
    """Raw 16-channel mesh recording (4x4): beta + 1/f LFP spread over the array, 60 Hz, rat ECG
    (360 bpm), EMG bursts, one unit under one contact, one bad contact, sensor noise."""
    from scipy import signal as ss
    rng = np.random.default_rng(seed)
    n = int(fs * dur)
    t = np.arange(n) / fs
    rr, cc = np.meshgrid(np.arange(4), np.arange(4), indexing="ij")
    rr, cc = rr.ravel(), cc.ravel()

    def blob(r0, c0, w):
        return np.exp(-((rr - r0) ** 2 + (cc - c0) ** 2) / (2 * w * w))

    def pink(alpha):
        w = np.fft.rfft(rng.normal(size=n))
        w[1:] /= np.fft.rfftfreq(n, 1 / fs)[1:] ** (alpha / 2)
        w[0] = 0
        return np.fft.irfft(w, n)

    srcs = {}
    srcs["beta"] = (np.sin(2 * np.pi * 20 * t + np.cumsum(rng.normal(size=n)) * 0.3 / np.sqrt(fs))
                    * (1 + 0.5 * pink(2) / pink(2).std()), 40 * blob(1.5, 1.5, 2))
    srcs["lfp"] = (pink(2), 60 * blob(0, 3, 1.5))
    srcs["line"] = (sum(np.sin(2 * np.pi * 60 * k * t + k) / k for k in (1, 2, 3)), 20 * (0.5 + rng.random(16)))
    ecg = np.zeros(n)
    beat = ss.windows.gaussian(40, 8)
    tb = 0.05
    while tb < dur - 0.1:
        ecg[int(tb * fs):int(tb * fs) + 40] += beat
        tb += 60 / 360 * (1 + 0.03 * rng.normal())
    srcs["heart"] = (ecg, 15 * (0.8 + 0.4 * rng.random(16)))
    env = ss.filtfilt(*ss.butter(2, 0.5, fs=fs), rng.normal(size=n))
    srcs["emg"] = (ss.filtfilt(*ss.butter(4, [20, 450], "bandpass", fs=fs), rng.normal(size=n))
                   * (env > 0.5 * env.std()), 30 * rng.normal(size=16))
    unit = np.zeros(n)
    wf = -np.diff(ss.windows.gaussian(16, 2))
    for i in rng.integers(0, n - 20, int(15 * dur)):
        unit[i:i + len(wf)] += wf
    one = np.zeros(16)
    one[5] = 1
    srcs["unit"] = (unit, 80 * one)
    one = np.zeros(16)
    one[10] = 1
    srcs["bad"] = (pink(1.5) / pink(1.5).std() + 8 * ((rng.random(n) < 1e-4).cumsum() % 2), 100 * one)
    X = 3 * rng.normal(size=(16, n))
    for s, m in srcs.values():
        X += np.outer(m, s / s.std())
    x = SignalData(data=X.astype(np.float32), fs=fs, channels=list(range(1, 17)))
    return x, {k: v[0] for k, v in srcs.items()}


def test_ica_electrode_rules_on_a_rat_stn_mesh():
    x, srcs = _stn_mesh()
    out, _ = run("FastICA artifact removal", {"in": x}, classify="Electrode array (no positions)", max_iter=300)
    df = out["labels"].df
    S = out["sources"].data

    def label_of(name):
        r = [abs(np.corrcoef(S[j], srcs[name])[0, 1]) for j in range(len(S))]
        j = int(np.argmax(r))
        assert r[j] > 0.8, (name, r[j])
        return df.label[j], bool(df.removed[j])

    assert label_of("line") == ("Line noise", True)
    assert label_of("heart") == ("Heart", True)
    assert label_of("emg") == ("Muscle", True)
    assert label_of("unit") == ("Neural", False)
    assert label_of("bad") == ("Channel noise", False)  # labelled, kept unless chosen
    assert label_of("beta")[0] == "Neural"
    assert set(df.label[df.removed]) == {"Line noise", "Heart", "Muscle"}
    y = out["out"].data
    keep = abs(np.corrcoef(y[5], srcs["beta"])[0, 1]) / abs(np.corrcoef(x.data[5], srcs["beta"])[0, 1])
    assert keep > 0.95  # the beta LFP stays
    for name, before, after in (("line", 0.5, 0.2), ("heart", 0.25, 0.05), ("emg", 0.4, 0.05)):
        assert abs(np.corrcoef(x.data[0], srcs[name])[0, 1]) > before
        assert abs(np.corrcoef(y[0], srcs[name])[0, 1]) < after, name
    assert list(df.columns[:2]) == ["component", "label"] and "line_fraction" in df.columns
    assert "classes" in out["out"].history[-1]
import dataclasses
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QApplication

from nims.framework.core import load_plugins
from nims.framework.core import params as P
from nims.framework.core.registry import PROCESSORS
from nims.framework.datatype import EventData, SignalData
from nims.framework.graph import model as M

APP = QApplication.instance() or QApplication([])
load_plugins()
from nims.framework.gui.main_window import MainWindow  # noqa: E402

FS = 1000.0


def pump(cond=lambda: False, timeout=5.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        APP.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    APP.processEvents()
    return bool(cond())


def recording(n=5000):
    """4 channels; channel 4 ("TTL") has two 5 V pulses at 1 s and 3 s; 3 stored events."""
    rng = np.random.default_rng(0)
    data = rng.normal(size=(4, n)).astype(np.float32)
    data[3] = 0
    data[3, 1000:1050] = 5
    data[3, 3000:3050] = 5
    return SignalData(data=data, fs=FS, channels=[1, 2, 3, 4], channel_names=["", "", "", "TTL"],
                      events=EventData(np.array([0.5, 1.5, 2.5]), labels=["DIN1", "stim ch5", "DIN1"]))


def _window():
    w = MainWindow()
    w.resize(1200, 800)
    w.show()
    return w


def _data(w, obj, pos=QPointF(0, 0)):
    node = w.graph.add_node(M.DataNode())
    node.data = obj
    node.pos = (pos.x(), pos.y())
    return node


def _close(w, *windows):
    for x in windows:
        x.close()
    w.dirty = False
    w.live.wait(5000)
    w.close()
    pump(timeout=0.05)


def _visible(panel) -> list[str]:
    return [n for n, e in panel.editors.items() if e.isVisibleTo(panel)]


# --- ICA ------------------------------------------------------------------------------------------------
def test_ica_window_components():
    w = _window()
    win = None
    try:
        d = _data(w, recording())
        ica = w.add_processor("FastICA artifact removal", QPointF(250, 0))
        w.graph.connect(d, "out", ica, "in")
        panel = w.scene.node_items[ica.id].param_panel
        assert panel.editors["remove"].full_text().startswith("none")
        assert "threshold" not in _visible(panel)  # only with a reference channel
        w.on_double_click(ica)
        win = w._viewer_windows[ica.id]
        assert type(win).__name__ == "IcaWindow"
        table = win.components
        assert pump(lambda: win.sources is not None and table.table.rowCount() == 4, 30)
        assert [table.table.item(r, 0).text() for r in range(4)] == ["IC1", "IC2", "IC3", "IC4"]
        assert table.table.item(0, 1).data(Qt.DecorationRole) is not None  # preview of each component
        assert table.table.item(0, 2).text() == "–"  # no reference channel yet
        assert not win.row_visible("threshold")
        assert win.row_visible("classify") and not win.row_visible("iclabel_remove")  # ICLabel settings: when on
        # the reference channel from the input's channels: correlations appear, IC4 = the TTL pulses
        ref = win.controls["ref_channel"]
        assert ref.combo.itemText(4) == "4 (TTL)"
        ref.choose("4")
        assert ica.params.ref_channel == "4" and win.row_visible("threshold")
        assert pump(lambda: table.table.item(3, 2).text() == "+1.00", 30)
        assert "automatically" in table.table.item(3, 4).text() and table.table.item(0, 4).text() == ""
        assert table.table.item(3, 3).text() == "–"  # ICLabel off
        # tick components to remove; the stored text is unchanged ("1, 3")
        table.table.setCurrentCell(2, 0)
        table.tick([1, 3])
        assert ica.params.remove == "1, 3"
        assert panel.editors["remove"].full_text().startswith("IC1, IC3")
        assert pump(lambda: win.sources is not None and table.table.item(3, 2).text() == "+1.00", 30)
        pump(timeout=0.3)
        assert table.table.currentRow() == 2  # selection kept after the refresh
        assert [table.table.item(r, 0).checkState() == Qt.Checked for r in range(4)] == [True, False, True, False]
        assert win.plot_title.text().startswith("IC3")
        table.untick_all()
        assert ica.params.remove == ""
    finally:
        _close(w, *([win] if win else []))


def test_ica_window_iclabel_column():
    try:
        import mne_icalabel  # noqa: F401  (optional package)
    except ImportError:
        print("    skipped: mne-icalabel not installed")
        return
    w = _window()
    win = None
    try:
        x, _ = _eeg_with_blinks()
        d = _data(w, x)
        ica = w.add_processor("FastICA artifact removal", QPointF(250, 0))
        w.graph.connect(d, "out", ica, "in")
        ica.set_params(dataclasses.replace(ica.params, n_components=19))  # one ICA fit before the window's change
        w.on_double_click(ica)
        win = w._viewer_windows[ica.id]
        table = win.components
        assert not win.row_visible("iclabel_remove")
        win.set_field("classify", "ICLabel (scalp EEG)")
        assert win.row_visible("iclabel_remove") and win.row_visible("iclabel_threshold")
        assert "labels" in ica.outputs()
        win.set_field("iclabel_remove", ["Eye"])
        assert ica.params.iclabel_remove == "Eye"
        texts = lambda c: [table.table.item(r, c).text() for r in range(table.table.rowCount())]  # noqa: E731
        assert pump(lambda: table.table.rowCount() == 19 and any(t.startswith("Eye") for t in texts(3))
                    and any("removed" in t for t in texts(4)), 120)
        r = next(i for i, t in enumerate(texts(3)) if t.startswith("Eye"))
        assert "removed" in texts(4)[r] and sum("removed" in t for t in texts(4)) == 1
    finally:
        _close(w, *([win] if win else []))


# --- a long signal still in its file (large recordings) -----------------------------------------------------
def test_fastica_on_a_signal_in_its_file_equals_the_whole_computation_bit_for_bit():
    import dataclasses
    from nims.framework.datatype.lazy import ComputedArray
    from nims.modules.processor.preprocess import ica as ica_module
    from tests.helpers.in_file import in_file
    x, _brain, _blink = _ica_mixture()
    x = dataclasses.replace(x, data=x.data.astype(np.float32))
    chunk = ica_module.CHUNK
    ica_module.CHUNK = 3000                       # several of the block's own steps
    try:
        for params in [dict(ref_channel="5", threshold=0.7), dict(remove="2"), dict(),
                       dict(classify=ica_module.ELECTRODE)]:
            whole, _ = run("FastICA artifact removal", {"in": x}, **params)
            with in_file(x, piece_bytes=5 * 4 * 2500) as y:
                parts, _ = run("FastICA artifact removal", {"in": y}, **params)
                if "classify" not in params:
                    assert isinstance(parts["sources"].data, ComputedArray)
                for port in ("out", "sources"):
                    np.testing.assert_array_equal(np.asarray(parts[port].data), whole[port].data,
                                                  err_msg=f"{params} {port}")
                np.testing.assert_array_equal(parts["out"].data[[0, 3], 4321:12345],
                                              whole["out"].data[[0, 3], 4321:12345])
                assert parts["out"].history[-1]["removed"] == whole["out"].history[-1]["removed"]
    finally:
        ica_module.CHUNK = chunk
