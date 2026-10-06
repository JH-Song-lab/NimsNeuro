"""Recording events from files (MNE annotations, NWB trials / annotations), the Events "From recording"
source, PSTH + raster, Measure (and its editor window), Condition difference, Epoch time-frequency
(ERSP / ITC) and their scopes (offscreen GUI)."""
import dataclasses
import os
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import numpy as np
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QApplication

from nims.core import load_plugins
from nims.core.registry import PROCESSORS, find_reader
from nims.core.warnings import collect
from nims.data import ClusterData, DataObject, EpochedData, EventData, SignalData, SpikeData, TableData
from nims.data.epoch_tfr import EpochTfrData
from nims.data.psth import PsthData
from nims.graph import model as M
from nims.graph.engine import Engine

APP = QApplication.instance() or QApplication([])
load_plugins()

from nims.gui.main_window import MainWindow  # noqa: E402  (needs the QApplication)
from nims.gui.scopes import SCOPES, load_scopes  # noqa: E402

load_scopes()
FS = 1000.0


def run(name, inputs, **params):
    spec = PROCESSORS[name]
    return spec.run(spec.params_cls(**params), inputs)


def expect_error(fn, *fragments):
    try:
        fn()
    except ValueError as e:
        for f in fragments:
            assert f in str(e), (f, str(e))
        return
    raise AssertionError("ValueError expected")


def pump(cond=lambda: False, timeout=5.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        APP.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    APP.processEvents()
    return bool(cond())


def scope(name):
    return next(s for s in SCOPES if s.name == name)


def bump_epochs(n_ch=2, fs=FS):
    """6 epochs (-0.2 … 0.6 s): label "a" has a +5 Gaussian bump at 0.1 s, "b" a -3 bump at 0.3 s."""
    t = np.arange(int(0.8 * fs)) / fs - 0.2
    a = 5 * np.exp(-((t - 0.1) / 0.02) ** 2)
    b = -3 * np.exp(-((t - 0.3) / 0.03) ** 2)
    data = np.zeros((6, n_ch, len(t)))
    labels = ["a", "b", "a", "b", "a", "b"]
    for e, lab in enumerate(labels):
        data[e, :, :] = (a if lab == "a" else b) * (1 + 0.1 * e)  # epochs differ a little
        data[e, 1, :] *= 2  # channel 2 = twice channel 1
    return EpochedData(data=data.astype(np.float32), fs=fs, channels=[1, 2], t_pre=0.2,
                       epoch_onsets=np.arange(6) * 2.0 + 1.0, epoch_labels=labels, bad_channels=[])


# --- events stored in the recording ---------------------------------------------------------------
def test_events_from_recording():
    x = SignalData(data=np.zeros((1, 5000)), fs=FS, channels=[1], t0=1.0,
                   event_times=[1.5, 2.0, 3.0, 4.5], event_labels=["DIN1", "stim ch5", "DIN1", ""])
    e = run("Events", {"in": x}, source="From recording")["out"]
    assert list(e.times) == [1.5, 2.0, 3.0, 4.5] and e.labels == ["DIN1", "stim ch5", "DIN1", "event"]
    e = run("Events", {"in": x}, source="From recording", only="stim ch5, DIN1")["out"]
    assert list(e.times) == [1.5, 2.0, 3.0]  # absolute times, "relative" does not apply
    expect_error(lambda: run("Events", {"in": x}, source="From recording", only="DIN9"),
                 'no stored events with labels "DIN9"', "DIN1, event, stim ch5")
    expect_error(lambda: run("Events", {"in": None}, source="From recording"), "connect the recording")
    empty = SignalData(data=np.zeros((1, 100)), fs=FS, channels=[1])
    expect_error(lambda: run("Events", {"in": empty}, source="From recording"), "no stored events")
    # the events travel through signal blocks (derive) and npz files
    y = x.derive(x.data * 2)
    assert list(y.event_times) == list(x.event_times) and y.event_labels == x.event_labels


def test_intan_din_and_stim_events_from_recording():
    from nims.io.writers import write
    fs = 20000.0
    x = SignalData(data=np.zeros((2, 4000), np.float32), fs=fs, channels=[1, 5], t0=1.0,
                   event_times=[1.01, 1.05, 1.07, 1.1], event_labels=["DIN1", "stim ch5", "DIN1", "stim ch5"])
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        with collect():
            p = write(x, os.path.join(tmp, "rec.rhs"))
        y = find_reader(p).func(p)
    e = run("Events", {"in": y}, source="From recording", only="DIN1")["out"]
    assert np.allclose(e.times, [1.01, 1.07], atol=1 / fs) and set(e.labels) == {"DIN1"}
    e = run("Events", {"in": y}, source="From recording", only="stim ch5")["out"]
    assert np.allclose(e.times, [1.05, 1.1], atol=1 / fs)
    expect_error(lambda: run("Events", {"in": y}, source="From recording", only="DIN7"), "DIN1", "stim ch5")


def test_mne_annotations_become_events():
    import mne
    info = mne.create_info(["a", "b"], FS, "eeg")
    raw = mne.io.RawArray(np.zeros((2, 5000)), info, first_samp=2000, verbose="error")
    raw.set_annotations(mne.Annotations([0.5, 1.0, 2.0, 3.0], [0, 0.2, 0, 0], ["stim", "BAD_x", "tone", "stim"]))
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "ann_raw.fif")
        raw.save(p, overwrite=True, verbose="error")
        spec = find_reader(p)
        x = spec.func(p)
        assert x.t0 == 2.0  # first_samp / fs; annotation times are on the same clock
        assert np.allclose(x.event_times, [2.5, 4.0, 5.0]) and x.event_labels == ["stim", "tone", "stim"]
        assert np.allclose(x.bad_intervals, [[3.0, 3.2]])
        assert spec.probe(p)["summary"]["events"] == 3 and x.summary()["events"] == 3
        e = run("Events", {"in": x}, source="From recording", only="stim")["out"]
        E = run("Epochs", {"in": x, "events": e}, before=0.1, after=0.2)["out"]
        assert E.n_epochs == 2 and E.epoch_labels == ["stim", "stim"]


def test_nwb_trials_and_annotations_become_events():
    from pynwb import NWBHDF5IO
    from pynwb.misc import AnnotationSeries

    from nims.io.writers import write
    x = SignalData(data=np.zeros((2, 4000), np.float32), fs=FS, channels=[1, 2], t0=0.0)
    with tempfile.TemporaryDirectory() as tmp:
        p = write(x, os.path.join(tmp, "rec.nwb"))
        with NWBHDF5IO(p, "a") as io:
            nwb = io.read()
            nwb.add_trial_column("condition", "stimulus condition")
            for a, cond in [(0.5, "left"), (1.5, "right"), (2.5, "left")]:
                nwb.add_trial(start_time=a, stop_time=a + 0.5, condition=cond)
            nwb.add_acquisition(AnnotationSeries(name="marks", data=["lick", "reward"], timestamps=[1.0, 3.0]))
            io.write(nwb)
        y = find_reader(p).func(p)
        assert np.allclose(y.event_times, [0.5, 1.0, 1.5, 2.5, 3.0])
        assert y.event_labels == ["left", "lick", "right", "left", "reward"]
        assert find_reader(p).probe(p)["summary"]["events"] == 5
        e = run("Events", {"in": y}, source="From recording", only="left")["out"]
        assert list(e.times) == [0.5, 2.5]


# --- PSTH -------------------------------------------------------------------------------------------
def spikes_around(events, offsets, channel, extra=()):
    t = np.sort(np.concatenate([np.add.outer(events, offsets).ravel(), np.asarray(extra, float)]))
    return t, np.full(len(t), channel)


def test_psth_counts_and_rates():
    ev = EventData(times=np.arange(10) * 2.0 + 1.0, labels=["s", "t"] * 5)
    t1, c1 = spikes_around(ev.times, [0.012, 0.031, 0.05], 1)        # 0.05 lies exactly on a bin edge
    t2, c2 = spikes_around(ev.times, [-0.04], 2, extra=[0.3, 25.0])  # extras fall outside every window
    times = np.r_[t1, t2]
    order = np.argsort(times)
    sp = SpikeData(fs=FS, channels=[1, 2, 3], spike_channel=np.r_[c1, c2][order],
                   peak_index=np.round(times[order] * FS).astype(np.int64), waveforms=np.zeros((len(times), 4)))
    out = run("PSTH", {"spikes": sp, "events": ev}, before=0.05, after=0.1, bin_ms=10)
    p, table = out["psth"], out["table"]
    assert isinstance(p, PsthData) and isinstance(table, TableData)
    assert p.units == ["1", "2"] and p.n_trials == 10 and len(p.bin_edges) == 16
    df = table.df
    assert list(df.columns) == ["unit", "channel", "label", "bin_start", "bin_end", "count", "trials", "rate_hz"]
    u1 = df[df.unit == "1"]
    hits = dict(zip(np.round(u1.bin_start, 3), u1["count"]))
    assert hits[0.01] == 10 and hits[0.03] == 10 and hits[0.05] == 10 and u1["count"].sum() == 30
    assert np.allclose(u1.rate_hz[u1["count"] == 10], 10 / (10 * 0.01))  # 100 Hz
    u2 = df[df.unit == "2"]
    assert u2["count"].sum() == 10 and dict(zip(np.round(u2.bin_start, 3), u2["count"]))[-0.04] == 10
    trial, rel = p.spikes_of(0)
    assert len(trial) == 30 and np.allclose(sorted(set(np.round(rel, 4))), [0.012, 0.031, 0.05])
    # split by label, one unit, only one label
    out = run("PSTH", {"spikes": sp, "events": ev}, before=0.05, after=0.1, bin_ms=50, split_labels=True, units="1")
    df = out["table"].df
    assert set(df.label) == {"s", "t"} and set(df.unit) == {"1"} and set(df.trials) == {5}
    assert df[df.label == "s"]["count"].sum() == 15
    out = run("PSTH", {"spikes": sp, "events": ev}, labels="t", bin_ms=50)
    assert out["psth"].n_trials == 5 and out["psth"].labels() == ["t"]
    expect_error(lambda: run("PSTH", {"spikes": sp, "events": ev}, units="9"), "unknown unit", "Units: 1, 2")
    expect_error(lambda: run("PSTH", {"spikes": sp, "events": ev}, labels="zz"), "no events with labels")
    # trials overlapping a bad interval are dropped
    sp.bad_intervals = [[2.9, 3.05]]
    with collect() as w:
        out = run("PSTH", {"spikes": sp, "events": ev}, before=0.05, after=0.1, bin_ms=10)
    assert out["psth"].n_trials == 9 and any("bad interval" in m for m in w.messages)
    with tempfile.TemporaryDirectory() as tmp:
        f = os.path.join(tmp, "p.npz")
        out["psth"].save(f)
        back = DataObject.load(f)
        assert isinstance(back, PsthData) and back.units == out["psth"].units
        assert np.array_equal(back.histogram(0)[0], out["psth"].histogram(0)[0])


def test_psth_per_cluster():
    ev = EventData(times=[1.0, 2.0, 3.0], labels=["x"] * 3)
    t = np.array([1.01, 1.02, 2.01, 2.02, 3.01, 3.02, 5.0])
    cl = ClusterData(fs=FS, channels=[4], spike_channel=np.full(7, 4), peak_index=np.round(t * FS).astype(np.int64),
                     waveforms=np.zeros((7, 4)), labels=np.array([0, 1, 0, 1, 0, -1, 1]))
    out = run("PSTH", {"spikes": cl, "events": ev}, before=0.0, after=0.05, bin_ms=50)
    assert out["psth"].units == ["4/0", "4/1"] and "cluster" in out["table"].df.columns
    assert list(out["table"].df["count"]) == [3, 2]  # the unclustered spike (-1) is left out
    out = run("PSTH", {"spikes": cl, "events": ev}, before=0.0, after=0.05, bin_ms=50, unit_mode="per channel")
    assert out["psth"].units == ["4"] and list(out["table"].df["count"]) == [6]
    out = run("PSTH", {"spikes": cl, "events": ev}, before=0.0, after=0.05, bin_ms=50, units="4/1")
    assert out["psth"].units == ["4/1"]


# --- Measure ----------------------------------------------------------------------------------------
def test_measure_values():
    E = bump_epochs()
    t = E.epoch_time()
    df = run("Measure", {"epochs": E, "signal": None}, start=0.0, end=0.2, m_area=True, m_rms=True)["out"].df
    assert len(df) == 12 and list(df.columns[:5]) == ["channel", "name", "epoch", "label", "onset_s"]
    r = df[(df.channel == 1) & (df.epoch == 1)].iloc[0]
    w = (t >= 0) & (t <= 0.2 + 1e-12)
    y = E.data[0, 0].astype(np.float64)[w]
    assert np.isclose(r.peak, 5.0, atol=1e-4) and np.isclose(r.peak_latency_s, 0.1)
    assert np.isclose(r["mean"], y.mean()) and np.isclose(r.area, np.trapezoid(y, t[w]))
    assert np.isclose(r.area, 5 * 0.02 * np.sqrt(np.pi), rtol=1e-3)  # integral of the Gaussian bump
    assert np.isclose(r.rms, np.sqrt((y ** 2).mean())) and r.label == "a" and r.onset_s == 1.0
    assert np.isclose(df[(df.channel == 2) & (df.epoch == 1)].iloc[0].peak, 10.0, atol=1e-3)
    # min / abs polarity on the "b" epochs, label average rows
    df = run("Measure", {"epochs": E, "signal": None}, start=0.2, end=0.5, polarity="min",
             rows="label average")["out"].df
    assert len(df) == 4 and set(df.label) == {"a", "b"} and set(df.epochs) == {3}
    rb = df[(df.channel == 1) & (df.label == "b")].iloc[0]
    avg_b = E.data[[1, 3, 5], 0].astype(np.float64).mean(axis=0)
    assert np.isclose(rb.peak, avg_b.min(), atol=1e-6) and np.isclose(rb.peak_latency_s, 0.3)
    absr = run("Measure", {"epochs": E, "signal": None}, start=0.2, end=0.5, polarity="abs")["out"].df
    assert absr.iloc[1].peak < 0  # "abs" keeps the sign
    # signal input: time from the data start; bad channels skipped
    avg = run("Epoch average", {"in": E}, labels="a")["out"]
    avg.bad_channels = [2]
    df = run("Measure", {"epochs": None, "signal": avg}, start=0.25, end=0.35, m_mean=False)["out"].df
    assert list(df.channel) == [1] and np.isclose(df.iloc[0].peak_latency_s, 0.3)  # 0.1 s after onset
    assert "mean" not in df.columns
    with collect() as wmsg:
        run("Measure", {"epochs": E, "signal": None}, start=0.5, end=0.9)
    assert any("clipped" in m for m in wmsg.messages)
    expect_error(lambda: run("Measure", {"epochs": E, "signal": avg}), "not both")
    expect_error(lambda: run("Measure", {"epochs": None, "signal": None}), "connect epochs")
    expect_error(lambda: run("Measure", {"epochs": E, "signal": None}, start=1.0, end=2.0), "outside the data")
    expect_error(lambda: run("Measure", {"epochs": E, "signal": None}, start=0.2, end=0.1), "must be after")
    expect_error(lambda: run("Measure", {"epochs": E, "signal": None}, m_peak=False, m_latency=False,
                             m_mean=False), "no measurement")
    spec = PROCESSORS["Measure"]
    assert spec.describe(spec.params_cls(start=0.1, end=0.25, polarity="min")) == [
        ("Window", "0.1 – 0.25 s"), ("Measure", "peak (min), latency, mean"), ("Rows", "each epoch")]
    from nims.core.params import describe as fields
    assert all(f.hidden for f in fields(spec.params_cls)) and spec.window == "Measure"


def test_condition_difference():
    E = bump_epochs()
    d = run("Condition difference", {"in": E}, label_a="a", label_b="b")["out"]
    want = E.data[[0, 2, 4]].astype(np.float64).mean(axis=0) - E.data[[1, 3, 5]].astype(np.float64).mean(axis=0)
    assert isinstance(d, SignalData) and d.t0 == -0.2 and np.allclose(d.data, want, atol=1e-5)
    d = run("Condition difference", {"in": E}, label_a="a, b", label_b="b", method="median")["out"]
    assert d.n_samples == E.data.shape[2]
    expect_error(lambda: run("Condition difference", {"in": E}, label_a="a", label_b="zz"),
                 "'zz'", "condition B", '"a", "b"')
    expect_error(lambda: run("Condition difference", {"in": E}, label_a="", label_b="b"), "condition A")


# --- Epoch time-frequency -----------------------------------------------------------------------------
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


def test_epoch_tfr_ersp_itc():
    E = burst_epochs()
    r = run("Epoch time-frequency", {"in": E}, fmin=5, fmax=60, n_freqs=30)["out"]
    assert isinstance(r, EpochTfrData) and r.ersp.shape == (2, 30, 300) and r.unit == "%"
    fi, ti = np.unravel_index(np.argmax(r.ersp[0]), r.ersp[0].shape)
    assert 17 <= r.freqs[fi] <= 23 and 0.2 <= r.times[ti] <= 0.5, (r.freqs[fi], r.times[ti])
    assert r.ersp[0].max() > 1000 and r.ersp[0].max() > 5 * np.abs(r.ersp[1]).max()  # >10× the baseline power
    assert abs(np.median(r.ersp[0][:, r.times < -0.1])) < 50  # baseline ≈ 0 %
    # amplitude scale: a sine of amplitude 5 has power 25 (no baseline)
    p = run("Epoch time-frequency", {"in": E}, fmin=20, fmax=20, n_freqs=1, baseline="none", step_ms=0)["out"]
    assert p.ersp.shape == (2, 1, 1500) and np.isclose(p.ersp[0, 0, np.argmin(abs(p.times - 0.35))], 25, rtol=0.15)
    db = run("Epoch time-frequency", {"in": E}, fmin=20, fmax=20, n_freqs=1, baseline="dB")["out"]
    assert db.ersp[0, 0].max() > 20  # dB
    # ITC: random phase -> low, phase-locked burst -> close to 1
    assert r.itc[0][fi, ti] < 0.5
    L = run("Epoch time-frequency", {"in": burst_epochs(locked=True)}, fmin=20, fmax=20, n_freqs=1)["out"]
    assert L.itc[0, 0, np.argmin(abs(L.times - 0.35))] > 0.95 and L.itc[1, 0].mean() < 0.4
    with collect() as w:
        run("Epoch time-frequency", {"in": E}, fmin=1, fmax=10, n_freqs=3, cycles=7)
    assert any("longer than the epoch" in m for m in w.messages)
    post = EpochedData(data=E.data[:, :, 500:], fs=FS, channels=[1, 2], t_pre=0.0, epoch_labels=E.epoch_labels)
    expect_error(lambda: run("Epoch time-frequency", {"in": post}), "time before the onset")
    expect_error(lambda: run("Epoch time-frequency", {"in": E}, fmax=600), "below half the sampling rate")
    with tempfile.TemporaryDirectory() as tmp:
        f = os.path.join(tmp, "tfr.npz")
        r.save(f)
        back = DataObject.load(f)
        assert isinstance(back, EpochTfrData) and np.allclose(back.ersp, r.ersp) and back.baseline == r.baseline


# --- scopes -------------------------------------------------------------------------------------------
def test_new_scopes():
    ev = EventData(times=np.arange(6) * 1.0 + 0.5, labels=["s", "t"] * 3)
    t = np.sort(np.add.outer(ev.times, [0.01, 0.02]).ravel())
    sp = SpikeData(fs=FS, channels=[1], spike_channel=np.ones(len(t), int), peak_index=np.round(t * FS).astype(int),
                   waveforms=np.zeros((len(t), 4)))
    p = run("PSTH", {"spikes": sp, "events": ev}, before=0.1, after=0.1, bin_ms=10)["psth"]
    s = scope("PSTH + raster").factory(p, "t", None)
    assert "6 trials" in s.info.text() and "12 spikes" in s.info.text()
    s.label_combo.setCurrentText("t")
    assert s.chosen_labels() == ["t"] and "3 trials" in s.info.text()
    s.update_data(p)
    s.close()
    r = run("Epoch time-frequency", {"in": burst_epochs(n=5)}, fmin=10, fmax=30, n_freqs=5)["out"]
    s = scope("Epoch time-frequency").factory(r, "t", None)
    assert s.values().shape == (5, len(r.times))
    s.show_itc(True)
    assert np.allclose(s.values(), r.itc[0])
    s.picker.set_row(1)
    s.redraw()
    s.update_data(r)
    s.close()
    E = bump_epochs()
    s = scope("Epochs (overlay + average)").factory(E, "t", None)
    s.overlay_box.setChecked(True)
    assert len(s.label_curves) == 2 and not s.label_combo.isEnabled()
    assert np.allclose(s.label_curves[0].yData, E.data[[0, 2, 4], 0].astype(np.float64).mean(axis=0))
    s.overlay_box.setChecked(False)
    assert not s.label_curves
    s.close()


# --- Measure editor window ------------------------------------------------------------------------------
def test_measure_window():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ep.npz")
        bump_epochs().save(path)
        w = MainWindow()
        w.resize(1200, 800)
        w.show()
        w.add_data_files([path], QPointF(0, 0))
        data = next(n for n in w.graph.nodes.values() if isinstance(n, M.DataNode))
        node = w.add_processor("Measure", QPointF(200, 0))
        w.graph.connect(data, "out", node, "epochs")
        assert w._has_editor_window(node)
        panel = w.scene.node_items[node.id].param_panel
        assert panel.edit_button is not None and not panel.editors and "0 – 0.1 s" in panel.summary.text()
        w.on_double_click(node)
        win = w._viewer_windows[node.id]
        try:
            assert pump(lambda: win.input is not None and len(win.wave) == 800)
            assert win.label_combo.count() == 3 and win.rows_combo.isVisible()
            win.label_combo.setCurrentIndex(1)  # average of "a"
            assert np.isclose(win.wave.max(), 5 * 1.2)  # epochs 1, 3, 5 of "a": ×1.0, 1.2, 1.4
            assert "peak (max)" in win.preview.text() and "6" in win.preview.text()
            win.set_window(0.05, 0.15)
            assert (node.params.start, node.params.end) == (0.05, 0.15)
            assert win.region.getRegion() == (0.05, 0.15)
            vals = win.preview_values()
            assert np.isclose(vals["peak"], 6.0, atol=1e-3) and np.isclose(vals["peak_latency_s"], 0.1)
            # dragging the cursors: numbers follow while dragging, the block when the drag ends
            before = win.preview.text()
            win.region.setRegion((0.2, 0.45))
            assert np.isclose(win.start_spin.value(), 0.2) and node.params.start == 0.05
            assert win.preview.text() != before and "0.2 s" in win.preview.text()  # latency at the window start
            win.region.sigRegionChangeFinished.emit(win.region)
            assert pump(lambda: node.params.start == 0.2 and node.params.end == 0.45)
            win.label_combo.setCurrentIndex(2)  # "b"
            win.checks["m_area"].setChecked(True)
            win.polarity.setCurrentText("min")
            assert node.params.m_area and node.params.polarity == "min"
            assert "area" in win.preview.text() and "-3.9" in win.preview.text()  # avg of b: -3 × 1.3
            win.end_spin.setValue(0.1)  # typed an end before the start: the start moves along
            assert node.params.end == 0.1 and node.params.start < 0.1
            win.rows_combo.setCurrentText("label average")
            assert node.params.rows == "label average"
            for key in ("m_peak", "m_latency", "m_mean", "m_area"):
                win.checks[key].setChecked(False)
            assert "Tick at least one" in win.preview.text()
            win.checks["m_rms"].setChecked(True)
            win.set_window(0.0, 0.6)
            pump(timeout=0.2)
            assert "RMS" in panel.summary.text() and "label average" in panel.summary.text()
            # edited elsewhere -> the window follows
            node.set_params(dataclasses.replace(node.params, start=0.3, end=0.4))
            assert pump(lambda: np.isclose(win.start_spin.value(), 0.3))
            assert win.region.getRegion() == (0.3, 0.4)
            # the block computes the table in the pipeline
            ram = w.graph.add_node(M.SinkNode("ram"))
            w.graph.connect(node, "out", ram, "in")
            assert Engine(log=lambda *_: None).run(w.graph, [ram]) == []
            assert list(ram.result.df.columns) == ["channel", "name", "label", "epochs", "rms"]
        finally:
            win.close()
            w.dirty = False
            w.live.wait(5000)
            w.close()
            pump(timeout=0.05)


def test_events_psth_in_graph():
    g = M.Graph()
    d = g.add_node(M.DataNode())
    d.data = SignalData(data=np.zeros((1, 5000)), fs=FS, channels=[1], event_times=[1.0, 2.0, 3.0],
                        event_labels=["go"] * 3)
    s = g.add_node(M.DataNode())
    t = np.array([1.01, 2.01, 3.01, 3.02])
    s.data = SpikeData(fs=FS, channels=[1], spike_channel=np.ones(4, int), peak_index=np.round(t * FS).astype(int),
                       waveforms=np.zeros((4, 4)))
    ev = g.add_node(M.ProcessorNode("Events", {"source": "From recording"}))
    ps = g.add_node(M.ProcessorNode("PSTH", {"before": 0.0, "after": 0.05, "bin_ms": 50}))
    ram = g.add_node(M.SinkNode("ram"))
    g.connect(d, "out", ev, "in")
    g.connect(s, "out", ps, "spikes")
    g.connect(ev, "out", ps, "events")
    g.connect(ps, "table", ram, "in")
    assert Engine(log=lambda *_: None).run(g) == []
    assert list(ram.result.df["count"]) == [4] and np.isclose(ram.result.df.rate_hz[0], 4 / 3 / 0.05)
