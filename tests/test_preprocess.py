"""Preprocess blocks: stim artifact removal, bad channel interpolation, line noise removal, envelope,
Hilbert, ICA and whitening (Qt-free, checks the math on synthetic signals)."""
import numpy as np

from nims.core import load_plugins
from nims.core.registry import PROCESSORS
from nims.core.warnings import collect
from nims.data import EventData, SignalData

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


def sine(f, n, fs=FS, amp=1.0, phase=0.0):
    return amp * np.sin(2 * np.pi * f * np.arange(n) / fs + phase)


def test_blocks_registered_in_preprocess():
    for name in ["Stim artifact removal", "Bad channel interpolation", "Line noise removal", "Envelope",
                 "Hilbert (amplitude & phase)", "ICA artifact removal", "Whitening"]:
        assert PROCESSORS[name].category == "Preprocess", name


# --- stimulation artifact removal --------------------------------------------------------------
def test_stim_linear_replaces_window_only():
    n = 2000
    base = np.vstack([np.linspace(0, 10, n), np.linspace(5, -5, n)])     # straight lines
    data = base.copy()
    pulses = [500, 1200]
    for s in pulses:
        data[:, s - 1:s + 4] += 1000.0                                    # artifact: 1 ms before, 3 ms after
    x = SignalData(data=data, fs=FS, channels=[1, 2], t0=2.0, event_times=2.0 + np.array(pulses) / FS,
                   event_labels=["stim", "stim"])
    out, _ = run("Stim artifact removal", {"in": x, "events": None}, before_ms=1.0, after_ms=3.0)
    y = out["out"].data
    assert np.allclose(y, base, atol=1e-3)                                # line restored inside the windows
    outside = np.ones(n, bool)
    for s in pulses:
        outside[s - 1:s + 4] = False
    assert np.array_equal(y[:, outside], data[:, outside].astype(np.float32))


def test_stim_events_input_labels_overlap_edges_and_methods():
    n = 1000
    data = np.ones((2, n)) * 3.0
    data[:, 100:110] = 50.0
    data[:, 0:3] = 50.0
    data[:, -2:] = 50.0
    ev = EventData(times=np.array([0.0, 0.102, 0.106, 0.999, 0.5]), labels=["s", "s", "s", "s", "tone"])
    x = SignalData(data=data, fs=FS, channels=[1, 2])
    for method in ["Linear interpolation", "Cubic (smooth join)", "Mean of surrounding samples"]:
        out, warns = run("Stim artifact removal", {"in": x, "events": ev}, before_ms=2.0, after_ms=3.0,
                         labels="s", method=method, context_ms=2.0)
        assert np.allclose(out["out"].data, 3.0), method                 # merged train + both edges filled
        assert any("start/end" in w for w in warns)
        assert out["out"].history[-1]["windows"] == 3                    # 0.102 / 0.106 joined
    out, _ = run("Stim artifact removal", {"in": x, "events": ev}, before_ms=0.0, after_ms=0.0, method="Zero",
                 labels="tone")
    assert out["out"].data[0, 500] == 0 and out["out"].data[0, 499] == 3 and out["out"].data[0, 501] == 3
    expect_error(lambda: run("Stim artifact removal", {"in": x, "events": ev}, labels="nope"), "nope", "tone")
    expect_error(lambda: run("Stim artifact removal", {"in": x, "events": None}), "no stimulation events")


# --- bad channel interpolation -------------------------------------------------------------------
def test_bad_channel_interp_adjacent_ids():
    rng = np.random.default_rng(0)
    data = rng.normal(size=(6, 500))
    x = SignalData(data=data, fs=FS, channels=[1, 2, 3, 4, 5, 6], bad_channels=[3, 6])
    out, _ = run("Bad channel interpolation", {"in": x})
    y = out["out"]
    assert np.allclose(y.data[2], (data[1] + data[3]) / 2, atol=1e-5)   # 2 and 4
    assert np.allclose(y.data[5], data[4], atol=1e-5)                    # only 5 (7 does not exist)
    assert np.array_equal(y.data[[0, 1, 3, 4]], data[[0, 1, 3, 4]].astype(np.float32))
    assert y.bad_channels == []
    out, _ = run("Bad channel interpolation", {"in": x}, keep_mark=True)
    assert out["out"].bad_channels == [3, 6]
    x2 = SignalData(data=data[:3], fs=FS, channels=[1, 2, 3], bad_channels=[1, 2])
    out, warns = run("Bad channel interpolation", {"in": x2})
    assert np.allclose(out["out"].data[1], data[2]) and np.allclose(out["out"].data[0], data[0])
    assert out["out"].bad_channels == [1] and any("No good neighbour" in w for w in warns)


def test_bad_channel_interp_probe_layout():
    from nims.data.probe import NIMS_32_8x4
    rng = np.random.default_rng(1)
    data = rng.normal(size=(32, 300))
    x = SignalData(data=data, fs=FS, channels=list(range(1, 33)), bad_channels=[23])   # grid number 22
    out, _ = run("Bad channel interpolation", {"in": x})
    r, c = [int(v[0]) for v in np.nonzero(NIMS_32_8x4.grid == 22)]
    nb = [NIMS_32_8x4.grid[r + dr, c + dc] for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]
          if 0 <= r + dr < 8 and 0 <= c + dc < 4]
    assert np.allclose(out["out"].data[22], data[nb].mean(axis=0), atol=1e-5)
    assert out["out"].history[-1]["layout"] == NIMS_32_8x4.name
    out, _ = run("Bad channel interpolation", {"in": x}, neighbours="Adjacent channel ids")
    assert np.allclose(out["out"].data[22], (data[21] + data[23]) / 2, atol=1e-5)


# --- line noise removal --------------------------------------------------------------------------
def _hum_signal(f_line=60.0, seconds=20, drift=0.0):
    n = int(seconds * FS)
    rng = np.random.default_rng(2)
    clean = np.vstack([sine(10, n) + 0.1 * rng.normal(size=n), sine(23, n, amp=0.5) + 0.1 * rng.normal(size=n)])
    hum = sine(f_line + drift, n, amp=5.0) + sine(2 * (f_line + drift), n, amp=2.0, phase=1.0)
    return clean, clean + hum[None, :] * np.array([[1.0], [0.5]])


def _power_at(y, f):
    spec = np.abs(np.fft.rfft(y, axis=-1)) ** 2
    freqs = np.fft.rfftfreq(y.shape[-1], 1 / FS)
    return spec[:, np.argmin(np.abs(freqs - f))]


def test_line_noise_regression_removes_hum_keeps_signal():
    clean, noisy = _hum_signal(drift=0.02)
    x = SignalData(data=noisy, fs=FS, channels=[1, 2])
    out, _ = run("Line noise removal", {"in": x}, freq=60.0, harmonics=3)
    y = out["out"].data
    assert np.all(_power_at(y, 60) < 1e-3 * _power_at(noisy, 60))
    assert np.all(_power_at(y, 120) < 1e-2 * _power_at(noisy, 120))
    err = np.sqrt(np.mean((y - clean) ** 2, axis=1))
    assert np.all(err < 0.05), err                                        # 10 / 23 Hz and noise kept
    assert np.allclose(_power_at(y, 10)[0], _power_at(clean, 10)[0], rtol=0.01)


def test_line_noise_notch_bank():
    clean, noisy = _hum_signal(f_line=50.0)
    x = SignalData(data=noisy, fs=FS, channels=[1, 2])
    out, _ = run("Line noise removal", {"in": x}, freq=50.0, harmonics=2, method="Notch filter bank (zero phase)")
    y = out["out"].data[:, 1000:-1000]
    assert np.all(_power_at(y, 50) < 1e-3 * _power_at(noisy[:, 1000:-1000], 50))
    err = np.sqrt(np.mean((y - clean[:, 1000:-1000]) ** 2, axis=1))
    assert np.all(err < 0.1), err
    out, warns = run("Line noise removal", {"in": x}, freq=50.0, harmonics=12)   # 500+ Hz skipped
    assert any("Nyquist" in w for w in warns)


# --- envelope / Hilbert ----------------------------------------------------------------------------
def test_envelope_methods():
    fs, n = 10000.0, 50000                                                # 100 samples per carrier cycle
    carrier = sine(100, n, fs=fs)
    am = 1.0 + 0.5 * sine(2, n, fs=fs)
    x = SignalData(data=np.vstack([am * carrier + 4.0, -am * carrier]), fs=fs, channels=[1, 2])
    rect, _ = run("Envelope", {"in": x}, method="Rectify |x|", remove_mean=False)
    assert np.allclose(rect["out"].data[1], np.abs(am * carrier), atol=1e-5)
    rms, _ = run("Envelope", {"in": x}, method="RMS (moving window)", window_ms=50.0)
    core = slice(5000, -5000)
    assert np.allclose(rms["out"].data[:, core], am[core] / np.sqrt(2), atol=0.01)
    lp, _ = run("Envelope", {"in": x}, method="Rectify + low-pass", cutoff_hz=10.0)
    assert lp["out"].data.min() >= 0
    assert np.allclose(lp["out"].data[:, core], am[core] * 2 / np.pi, atol=0.01)   # mean of |sin| = 2/pi


def test_hilbert_amplitude_and_phase():
    n = 4000
    t = np.arange(n) / FS
    x = SignalData(data=np.vstack([3.0 * np.cos(2 * np.pi * 8 * t), 3.0 * np.cos(2 * np.pi * 8 * t) + sine(80, n)]),
                   fs=FS, channels=[1, 2])
    out, _ = run("Hilbert (amplitude & phase)", {"in": x})
    core = slice(200, -200)
    assert np.allclose(out["amplitude"].data[0, core], 3.0, atol=1e-2)
    expected = np.angle(np.exp(1j * 2 * np.pi * 8 * t))
    assert np.allclose(np.angle(np.exp(1j * (out["phase"].data[0, core] - expected[core]))), 0, atol=1e-2)
    band, _ = run("Hilbert (amplitude & phase)", {"in": x}, low=4.0, high=12.0)
    assert np.allclose(band["amplitude"].data[1, 1000:-1000], 3.0, atol=0.02)   # 80 Hz filtered out
    assert np.allclose(band["phase"].data[1, 1000:-1000], out["phase"].data[0, 1000:-1000], atol=0.02)
    expect_error(lambda: run("Hilbert (amplitude & phase)", {"in": x}, low=12.0, high=4.0), "below High")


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
    out, _ = run("ICA artifact removal", {"in": x}, ref_channel="eog", threshold=0.7)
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
    again, _ = run("ICA artifact removal", {"in": x}, ref_channel="5", threshold=0.7)
    assert np.array_equal(again["out"].data, y)                           # deterministic


def test_ica_manual_removal_and_errors():
    x, brain, blink = _ica_mixture()
    out, warns = run("ICA artifact removal", {"in": x})
    assert np.allclose(out["out"].data, x.data, atol=1e-5) and any("No component" in w for w in warns)
    r = [abs(np.corrcoef(out["sources"].data[j], blink)[0, 1]) for j in range(4)]
    k = int(np.argmax(r)) + 1
    manual, _ = run("ICA artifact removal", {"in": x}, remove=str(k))
    assert abs(np.corrcoef(manual["out"].data[0], blink)[0, 1]) < 0.05
    expect_error(lambda: run("ICA artifact removal", {"in": x}, remove="9"), "not in 1..4")
    expect_error(lambda: run("ICA artifact removal", {"in": x}, remove="1, x"), '"x"')
    expect_error(lambda: run("ICA artifact removal", {"in": x}, ref_channel="ECG"), '"ECG" not found')


def _eeg_with_blinks():
    """20 scalp channels (10-20 names, common average): frontal blinks, occipital alpha, background."""
    import mne
    names = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8", "P7", "P3", "Pz", "P4",
             "P8", "O1", "Oz", "O2"]
    from nims.processing.preprocess._iclabel import _montage_name
    pos = mne.channels.make_standard_montage(_montage_name()).get_positions()["ch_pos"]
    P = np.array([pos[n] for n in names])
    fs, n = 250.0, 250 * 60
    rng = np.random.default_rng(0)
    t = np.arange(n) / fs

    def topo(c):
        return np.exp(-(np.linalg.norm(P - c, axis=1) / 0.06) ** 2)

    def pink():
        w = np.fft.rfft(rng.normal(size=n))
        w[1:] /= np.sqrt(np.fft.rfftfreq(n, 1 / fs)[1:])
        return np.fft.irfft(w, n)

    blink = np.zeros(n)
    for c in rng.integers(100, n - 100, 40):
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
    spec = PROCESSORS["ICA artifact removal"]
    assert "labels" not in spec.outputs_for(spec.params_cls()) and "labels" in spec.outputs_for(
        spec.params_cls(classify="ICLabel (scalp EEG)"))
    x, blink = _eeg_with_blinks()
    out, _ = run("ICA artifact removal", {"in": x}, n_components=19, classify="ICLabel (scalp EEG)", iclabel_remove="Eye")
    df = out["labels"].df
    assert list(df.columns[:3]) == ["component", "label", "probability"] and len(df) == 19
    eye = df[df.label == "Eye"]
    assert len(eye) == 1 and eye.probability.iloc[0] > 0.9 and eye.removed.iloc[0]
    assert (df.label == "Brain").any() and df.removed.sum() == 1
    assert out["out"].history[-1]["removed"] == [eye.component.iloc[0]]
    assert abs(np.corrcoef(out["out"].data[0], blink)[0, 1]) < 0.1 < abs(np.corrcoef(x.data[0], blink)[0, 1])
    only, _ = run("ICA artifact removal", {"in": x}, n_components=19, classify="ICLabel (scalp EEG)", iclabel_remove="")
    assert not only["labels"].df.removed.any() and np.allclose(only["out"].data, x.data, atol=1e-3)
    numbered = SignalData(data=x.data, fs=x.fs, channels=list(range(1, 21)))
    expect_error(lambda: run("ICA artifact removal", {"in": numbered}, classify="ICLabel (scalp EEG)"), "10-20 system", "1, 2, 3")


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
    out, _ = run("ICA artifact removal", {"in": x}, classify="Electrode array (no positions)", max_iter=300)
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


# --- whitening ------------------------------------------------------------------------------------
def test_whitening_identity_covariance_on_clean_data():
    rng = np.random.default_rng(4)
    n = 20000
    mix = rng.normal(size=(4, 4))
    data = mix @ rng.normal(size=(4, n)) + 10.0
    data[:, 5000:6000] += 500 * rng.normal(size=(4, 1000))               # artifact, marked bad
    bad = rng.normal(size=n) * 7
    x = SignalData(data=np.vstack([data, bad]), fs=FS, channels=[1, 2, 3, 4, 5], bad_channels=[5],
                   bad_intervals=[[5.0, 6.0]])
    out, _ = run("Whitening", {"in": x}, epsilon=0.0)
    y = out["out"].data
    keep = np.ones(n, bool)
    keep[5000:6000] = False
    cov = np.cov(y[:4, keep])
    assert np.allclose(cov, np.eye(4), atol=1e-3), cov
    W = y[:4, keep] @ np.linalg.pinv(data[:, keep] - data[:, keep].mean(axis=1, keepdims=True))
    assert np.allclose(W, W.T, atol=1e-3)                                 # ZCA: symmetric matrix
    assert np.array_equal(y[4], bad.astype(np.float32))
    dep = SignalData(data=np.vstack([data[:2], data[0] + data[1]]), fs=FS, channels=[1, 2, 3])
    expect_error(lambda: run("Whitening", {"in": dep}, epsilon=0.0), "linearly dependent")
    out, _ = run("Whitening", {"in": dep}, epsilon=1e-3)
    assert np.isfinite(out["out"].data).all()
