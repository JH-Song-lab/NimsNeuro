"""Ported blocks must reproduce the legacy UItest.py algorithms.

The `legacy_*` functions below are copied from UItest.py (loops and all) and used as reference.
"""
import os
import tempfile

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d

from nims.core import load_plugins
from nims.core.registry import PROCESSORS
from nims.core.warnings import collect
from nims.data import ClusterData, DataObject, SignalData, SpectrogramData, SpectrumData, SpikeData
from nims.graph.model import ProcessorNode
from nims.analysis.spectral.band_power import band_power
from nims.analysis.spike.threshold import detect_peaks, merge_ticks

from analysis_blocks import ANALYSES, run_analysis  # noqa: E402

load_plugins()
FS = 20000.0


def run(name, x, **params):
    if name in ANALYSES:  # former blocks, now algorithms used by the viewers
        return run_analysis(name, x, **params)
    spec = PROCESSORS[name]
    p = spec.params_cls(**params)
    return spec.run(p, {"in": x})["out"]


def spiky_signal(n_ch=4, seconds=2.0, seed=1):
    """Noise plus negative and positive spikes at known places."""
    rng = np.random.default_rng(seed)
    n = int(FS * seconds)
    data = rng.normal(0, 5, size=(n_ch, n))
    shape_a = -80 * np.exp(-0.5 * ((np.arange(40) - 20) / 3) ** 2)          # negative spike
    shape_b = 90 * np.exp(-0.5 * ((np.arange(40) - 20) / 6) ** 2)          # wider, other sign
    for ch in range(n_ch):
        for k, pos in enumerate(range(1000, n - 1000, 997)):
            data[ch, pos:pos + 40] += shape_a if k % 2 == 0 else shape_b * (-1 if ch % 2 else 1)
    return SignalData(data=data.astype(np.float32), fs=FS, channels=list(range(1, n_ch + 1)))


# --- legacy references (copied from UItest.py) ------------------------------
def legacy_detect(mode, data, high, low, pre_s, post_s, merge_s, fs):
    preTicks, postTicks = round(pre_s * fs), round(post_s * fs)
    mergeTicks = round(merge_s * fs) if mode == "Both" else round((preTicks + postTicks) / 4)
    if mode == "High":
        pts = [i for i, v in enumerate(data) if v > high]
    elif mode == "Low":
        pts = [i for i, v in enumerate(data) if v < low]
    else:
        pts = [i for i, v in enumerate(data) if v > high or v < low]
    out = []
    if pts:
        groups, cur = [], [pts[0]]
        for p in pts[1:]:
            if p - cur[-1] <= mergeTicks:
                cur.append(p)
            else:
                groups.append(cur)
                cur = [p]
        groups.append(cur)
        for g in groups:
            vals = [data[p] for p in g]
            if mode == "High":
                peak = g[vals.index(max(vals))]
            elif mode == "Low":
                peak = g[vals.index(min(vals))]
            else:
                peak = max(g, key=lambda p: abs(data[p]))
            if peak - preTicks > 0 and peak + postTicks < len(data) - 1:
                out.append(peak)
    return np.array(out, dtype=np.int64)


def legacy_smooth(data, method, window, order, sigma):
    if method == "Median":
        if window % 2 == 0:
            window += 1
        window = min(window, len(data) if len(data) % 2 == 1 else len(data) - 1)
        return signal.medfilt(data, kernel_size=max(window, 1))
    if method == "Gaussian":
        return gaussian_filter1d(data, sigma=sigma)
    if window % 2 == 0:
        window += 1
    window = min(window, len(data) if len(data) % 2 == 1 else len(data) - 1)
    return signal.savgol_filter(data, window_length=window, polyorder=min(order, window - 1))


# --- tests ------------------------------------------------------------------
def test_spike_detection_matches_legacy_all_modes():
    x = spiky_signal(n_ch=1, seconds=0.6)
    d = x.data[0].astype(np.float64)
    for mode, high, low in [("Low", 40, -40), ("High", 25, -40), ("Both", 25, -40), ("Low", 0, 0)]:
        pre, post = round(0.002 * FS), round(0.002 * FS)
        mine = detect_peaks(d, mode, high, low, pre, post, merge_ticks(mode, pre, post, 0.003, FS))
        ref = legacy_detect(mode, d, high, low, 0.002, 0.002, 0.003, FS)
        np.testing.assert_array_equal(mine, ref, err_msg=mode)
    assert len(ref) > 0


def test_spike_detect_block_waveforms():
    x = spiky_signal()
    s = run("Spike Detect", x, mode="Low", low=-40)
    assert isinstance(s, SpikeData) and s.n_spikes > 0
    assert s.waveforms.shape[1] == s.pre + s.post == 80
    # the snippet's sample at index `pre` is the detected peak
    for i in [0, s.n_spikes // 2, s.n_spikes - 1]:
        row = x.channels.index(int(s.spike_channel[i]))
        assert s.waveforms[i, s.pre] == x.data[row, s.peak_index[i]]
    assert set(s.counts()) == {1, 2, 3, 4}


def test_frequency_filter_types_and_nyquist():
    x = spiky_signal(n_ch=2, seconds=0.5)
    d64 = x.data.astype(np.float64)
    cases = [("Band-pass", dict(low=300.0, high=3000.0), ([300, 3000], "bandpass")),
             ("High-pass", dict(low=300.0, high=3000.0), (300, "highpass")),   # High cut ignored
             ("Low-pass", dict(low=300.0, high=3000.0), (3000, "lowpass"))]
    for mode, kw, (wn, btype) in cases:
        sos = signal.butter(4, wn, btype=btype, fs=FS, output="sos")
        np.testing.assert_allclose(run("Frequency filter", x, mode=mode, **kw).data,
                                   signal.sosfiltfilt(sos, d64, axis=-1), rtol=1e-4, atol=1e-3, err_msg=mode)
    with collect() as w:  # High cut above Nyquist: high-pass only, with a warning
        y = run("Frequency filter", x, low=300.0, high=15000.0)
    assert any("Nyquist" in m for m in w.messages)
    sos = signal.butter(4, 300, btype="highpass", fs=FS, output="sos")
    np.testing.assert_allclose(y.data, signal.sosfiltfilt(sos, d64, axis=-1), rtol=1e-4, atol=1e-3)
    for kw, fragment in ((dict(mode="Low-pass", high=15000.0), "below Nyquist"),
                         (dict(low=3000.0, high=300.0), "must be below High cut"),
                         (dict(mode="High-pass", low=0.0), "above 0 Hz")):
        try:
            run("Frequency filter", x, **kw)
            raise AssertionError(kw)
        except ValueError as e:
            assert fragment in str(e), (kw, str(e))


def test_old_blocks_load_as_their_replacements():
    """Saved workspaces with Bandpass / Highpass / Lowpass / Notch / Time divider / Select blocks."""
    def load(name, params):
        d = dict(ProcessorNode("Smooth").to_dict(), processor=name, title=name, params=params)
        return ProcessorNode.from_dict(d)
    hp = load("Highpass", {"freq": 150.0})
    assert hp.processor == hp.title == "Frequency filter"
    assert (hp.params.mode, hp.params.low, hp.params.order, hp.params.zero_phase) == ("High-pass", 150.0, 1, False)
    lp = load("Lowpass", {"freq": 900.0, "order": 3, "zero_phase": True})
    assert (lp.params.mode, lp.params.high, lp.params.order, lp.params.zero_phase) == ("Low-pass", 900.0, 3, True)
    bp = load("Bandpass", {"low": 300.0, "high": 6000.0, "order": 4, "zero_phase": True})
    assert (bp.params.mode, bp.params.low, bp.params.high) == ("Band-pass", 300.0, 6000.0)
    assert load("Bandpass", {"low": 0.0, "high": 3000.0}).params.mode == "Low-pass"   # 0 = that side off
    assert load("Bandpass", {"low": 5.0, "high": 0.0}).params.mode == "High-pass"
    nt = load("Notch", {"freq": 50.0, "harmonics": 2})
    assert nt.processor == "Line noise removal"
    assert (nt.params.freq, nt.params.harmonics, nt.params.q, nt.params.method) == (50.0, 2, 30.0,
                                                                             "Notch filter bank (causal)")
    assert load("Notch", {"zero_phase": True}).params.method == "Notch filter bank (zero phase)"
    td = load("Time divider", {"ranges": "0-1; 2-end"})
    assert td.processor == "Time editor" and set(td.outputs()) == {"out1", "out2"}
    sel = load("Select", {"channels": "1-2"})
    assert sel.spec is None and "Channel editor" in sel.error and "Time editor" in sel.error
    assert sel.to_dict()["params"] == {"channels": "1-2"}   # kept, so saving loses nothing


def test_filters_match_legacy():
    x = spiky_signal(n_ch=2, seconds=0.5)
    d64 = x.data.astype(np.float64)
    b, a = signal.butter(1, 200, "high", fs=FS)
    legacy = dict(order=1, zero_phase=False)  # legacy Highpass / Lowpass: 1st order, causal
    np.testing.assert_allclose(run("Frequency filter", x, mode="High-pass", low=200.0, **legacy).data,
                               signal.lfilter(b, a, d64, axis=-1), rtol=1e-4, atol=1e-3)
    b, a = signal.butter(1, 2000, "low", fs=FS)
    np.testing.assert_allclose(run("Frequency filter", x, mode="Low-pass", high=2000.0, **legacy).data,
                               signal.lfilter(b, a, d64, axis=-1), rtol=1e-4, atol=1e-3)
    ref = d64
    for h in (1, 2):
        b, a = signal.iirnotch(60 * h, 30, FS)
        ref = signal.lfilter(b, a, ref)
    notch = run("Line noise removal", x, freq=60.0, harmonics=2, q=30.0, method="Notch filter bank (causal)")
    np.testing.assert_allclose(notch.data, ref, rtol=1e-4, atol=1e-3)
    for method in ("Median", "Gaussian", "Savitzky-Golay"):
        got = run("Smooth", x, method=method, window=6, order=3, sigma=2.0).data
        ref = np.stack([legacy_smooth(r, method, 6, 3, 2.0) for r in d64])
        np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-3, err_msg=method)
    car = run("Re-reference", x, exclude="2").data
    np.testing.assert_allclose(car, d64 - d64[[0]].mean(axis=0, keepdims=True), atol=1e-3)


def test_psd_and_band_power():
    x = spiky_signal(n_ch=3, seconds=2.0)
    s = run("PSD", x, segment=1.0)
    assert isinstance(s, SpectrumData) and s.psd.shape[0] == 3
    f, ref = signal.welch(x.data[1], fs=FS, nperseg=int(FS))
    np.testing.assert_allclose(s.psd[1], ref, rtol=1e-6)
    avg = run("PSD", x, segment=1.0, average=True)
    np.testing.assert_allclose(avg.psd[0], s.psd.mean(axis=0), rtol=1e-6)
    assert avg.channels == ["mean"]
    assert band_power(f, ref, 30, 80) > 0


def test_spectrogram():
    x = spiky_signal(n_ch=2, seconds=0.5)
    s = run("Spectrogram", x, window=256, overlap=50, channels="2")
    f, t, ref = signal.spectrogram(x.data[1], fs=FS, nperseg=256, noverlap=128)
    assert isinstance(s, SpectrogramData) and s.channels == [2]
    np.testing.assert_allclose(s.sxx[0], ref, rtol=1e-4)


def test_clustering_separates_two_shapes_and_roundtrips():
    x = spiky_signal(n_ch=2)
    s = run("Spike Detect", x, mode="Both", high=40, low=-40)
    c = run("Spike Cluster", s, algorithm="KMeans", n_clusters=2)
    assert isinstance(c, ClusterData) and c.n_spikes == s.n_spikes
    for ch in (1, 2):
        assert c.cluster_ids(ch) == [0, 1]
    m = [r for r in c.metrics if r["channel"] == 1]
    assert len(m) == 2 and all(r["n"] > 5 for r in m) and all(r["sil"] > 0.5 for r in m)
    # legacy PCA: SVD of centered waveforms, U*S
    X = s.waveforms[s.spike_channel == 1].astype(np.float64)
    U, S, _ = np.linalg.svd(X - X.mean(0), full_matrices=False)
    np.testing.assert_allclose(np.abs(c.features[c.spike_channel == 1]), np.abs(U[:, :2] * S[:2]), rtol=1e-6)
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "c.npz")
        c.save(p)
        c2 = DataObject.load(p)
        assert isinstance(c2, ClusterData)
        np.testing.assert_array_equal(c2.labels, c.labels)
        assert c2.metrics[0]["label"] == c.metrics[0]["label"]
    gmm = run("Spike Cluster", s, algorithm="GMM", n_clusters=2)
    assert gmm.cluster_ids(1) == [0, 1]
