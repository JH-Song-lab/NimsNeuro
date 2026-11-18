"""Spectral analysis: PSD and spectrogram (clean segments only, good channels), outputs, display settings that
do not recompute, memory budget, and its window."""
import dataclasses
import os
import time

import numpy as np
from PySide6.QtCore import Qt
from scipy import signal

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.warnings import collect
from nims.framework.datatype import ClusterData, SignalData, SpectrogramData, SpectrumData
from nims.framework.datatype.annotations import annotate
from nims.framework.graph.model import DataNode, Graph, ProcessorNode

load_plugins()
FS = 1000.0


from helpers.analysis import run_analysis  # noqa: E402

def tone_signal(n_ch=4, seconds=20.0, seed=3, spikes=False):
    """Noise + a 10 Hz tone on every channel + a 60 Hz tone on odd rows (+ optional spikes)."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(FS * seconds)) / FS
    data = rng.normal(0, 5, size=(n_ch, len(t)))
    data += 40 * np.sin(2 * np.pi * 10 * t)
    data[1::2] += 20 * np.sin(2 * np.pi * 60 * t)
    if spikes:
        for ch in range(n_ch):
            for k, i in enumerate(rng.choice(np.arange(50, len(t) - 50), 40, replace=False)):
                data[ch, i - 2:i + 3] += (-300 if k % 2 else -150) * np.array([0.3, 0.8, 1, 0.8, 0.3])
    return SignalData(data=data.astype(np.float32), fs=FS, channels=list(range(1, n_ch + 1)))


def run(name, p=None, **inputs):
    spec = PROCESSORS[name]
    return spec.run(p if p is not None else spec.params_cls(), {**{k.rstrip("?"): None for k in spec.inputs}, **inputs})


def viewer_params(**kw):
    return PROCESSORS["Spectral analysis"].params_cls(**kw)


# --- annotation-aware processing --------------------------------------------------------
def test_psd_without_annotations_is_plain_welch():
    x = tone_signal()
    s = run_analysis("PSD", x, segment=2.0)
    f, ref = signal.welch(x.data, fs=FS, nperseg=2000, axis=-1)
    np.testing.assert_array_equal(s.freqs, f)
    np.testing.assert_array_equal(s.psd, ref)


def test_psd_uses_only_clean_segments_and_good_channels():
    x = tone_signal(seconds=20.0)
    dirty = x.derive(x.data.copy())
    dirty.data[:, 8000:10000] += 5000 * np.sign(np.sin(np.arange(2000) * 0.9))  # huge artifact 8–10 s
    y = annotate(dirty, intervals=[[8.0, 10.0]], channels=[2])
    with collect() as w:
        s = run_analysis("PSD", y, segment=2.0)
    assert s.channels == [1, 3, 4] and any("bad channel" in m for m in w.messages)
    rows = [0, 2, 3]
    _, a = signal.welch(y.data[rows, :8000], fs=FS, nperseg=2000, axis=-1)
    _, b = signal.welch(y.data[rows, 10000:], fs=FS, nperseg=2000, axis=-1)
    np.testing.assert_allclose(s.psd, (a * 8000 + b * 10000) / 18000, rtol=1e-5)
    # the artifact is gone: close to the PSD of the clean recording, far from the naive one
    clean = signal.welch(x.data[rows], fs=FS, nperseg=2000, axis=-1)[1]
    naive = signal.welch(y.data[rows], fs=FS, nperseg=2000, axis=-1)[1]
    hi = s.freqs > 100
    assert np.median(np.abs(s.psd[:, hi] / clean[:, hi] - 1)) < 0.2
    assert np.median(naive[:, hi] / clean[:, hi]) > 10
    avg = run_analysis("PSD", y, segment=2.0, average=True)
    np.testing.assert_allclose(avg.psd[0], s.psd.mean(axis=0), rtol=1e-5)


def test_psd_segment_shorter_than_clean_pieces():
    x = annotate(tone_signal(n_ch=2, seconds=3.0), intervals=[[1.0, 2.2]])
    with collect() as w:
        s = run_analysis("PSD", x, segment=10.0)
    assert len(s.freqs) == 1000 // 2 + 1 and np.all(np.isfinite(s.psd))  # nperseg reduced to 1 s
    assert any("reduced" in m for m in w.messages)


def test_spectrogram_frames_over_bad_intervals_are_nan():
    x = tone_signal(n_ch=2, seconds=4.0)
    plain = run_analysis("Spectrogram", x, window=256, overlap=50)
    f, t, ref = signal.spectrogram(x.data, fs=FS, nperseg=256, noverlap=128, axis=-1)
    np.testing.assert_allclose(plain.sxx, ref, rtol=1e-5)
    assert not np.isnan(plain.sxx).any()
    y = annotate(x, intervals=[[1.0, 1.5]])
    s = run_analysis("Spectrogram", y, window=256, overlap=50)
    starts = np.arange(len(t)) * 128
    bad = (starts + 256 > 1000) & (starts < 1500)
    assert bad.any() and (~bad).any()
    assert np.isnan(s.sxx[:, :, bad]).all()
    np.testing.assert_allclose(s.sxx[:, :, ~bad], ref[:, :, ~bad], rtol=1e-5)


# --- viewer blocks (compute) ---------------------------------------------------------------
def test_spectral_viewer_outputs_and_selected_channel():
    x = tone_signal()
    out = run("Spectral analysis", viewer_params(segment=2.0, channel="3"), **{"in": x})
    psd, sg = out["psd"], out["spectrogram"]
    assert isinstance(psd, SpectrumData) and isinstance(sg, SpectrogramData)
    np.testing.assert_array_equal(psd.psd, signal.welch(x.data, fs=FS, nperseg=2000, axis=-1)[1])
    assert sg.channels == list(x.channels) and sg.sxx.shape[0] == x.n_channels     # every channel by default
    for row in range(x.n_channels):
        np.testing.assert_allclose(sg.sxx[row], signal.spectrogram(x.data[row], fs=FS, nperseg=256, noverlap=128)[2],
                                   rtol=1e-5)
    shown = run("Spectral analysis", viewer_params(segment=2.0, channel="3", sg_channels="Shown channel"),
                **{"in": x})["spectrogram"]
    assert shown.channels == [3] and shown.sxx.shape[0] == 1
    chosen = run("Spectral analysis", viewer_params(segment=2.0, sg_channels="Chosen channels", sg_chosen="2, 4"),
                 **{"in": x})["spectrogram"]
    assert chosen.channels == [2, 4]
    # 60 Hz peak only on odd rows (channels 2, 4), 10 Hz everywhere
    f = psd.freqs
    assert psd.psd[1, np.argmin(abs(f - 60))] > 100 * psd.psd[0, np.argmin(abs(f - 60))]
    avg = run("Spectral analysis", viewer_params(segment=2.0, average=True), **{"in": x})["psd"]
    assert avg.averaged and avg.psd.shape[0] == 1
    np.testing.assert_allclose(avg.psd[0], psd.psd.mean(axis=0), rtol=1e-5)
    # bad channels are left out; the shown channel defaults to the first good one
    y = annotate(x, channels=[1])
    assert 1 not in run("Spectral analysis", viewer_params(segment=2.0), **{"in": y})["spectrogram"].channels
    assert run("Spectral analysis", viewer_params(segment=2.0, sg_channels="Shown channel"),
               **{"in": y})["spectrogram"].channels == [2]


def test_spectral_analysis_uses_its_one_input():
    raw = tone_signal(seed=1)
    hp = PROCESSORS["Frequency filter"].params_cls(mode="High-pass", low=30.0)
    filt = run("Frequency filter", hp, **{"in": raw})["out"]
    out = run("Spectral analysis", viewer_params(segment=2.0), **{"in": filt})
    np.testing.assert_array_equal(out["psd"].psd, signal.welch(filt.data, fs=FS, nperseg=2000, axis=-1)[1])
    np.testing.assert_allclose(out["spectrogram"].sxx[0],
                               signal.spectrogram(filt.data[0], fs=FS, nperseg=256, noverlap=128)[2], rtol=1e-5)
    # a workspace saved with the old Raw / Filtered choice still opens (the choice is ignored)
    from nims.framework.core.params import from_dict
    old = from_dict(PROCESSORS["Spectral analysis"].params_cls, {"psd_source": "Raw data", "segment": 2.0})
    assert old.segment == 2.0 and not hasattr(old, "psd_source")


def test_spectral_viewer_display_params_do_not_redo_welch():
    x = tone_signal()
    p = viewer_params(segment=2.0)
    a = run("Spectral analysis", p, **{"in": x})
    b = run("Spectral analysis", dataclasses.replace(p, channel="2", colormap="turbo", f_max=100.0), **{"in": x})
    assert b["psd"] is a["psd"] and b["spectrogram"] is a["spectrogram"]   # every channel is there already
    c = run("Spectral analysis", dataclasses.replace(p, segment=1.0), **{"in": x})
    assert c["psd"] is not a["psd"] and len(c["psd"].freqs) == 501


# --- live windows (offscreen) --------------------------------------------------------------
def _pump(app, cond, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    app.processEvents()
    return cond()


def build_pipeline(n_ch=8, seconds=20.0):
    """MainWindow + Data → Frequency filter → {Signal view (+ clustered spikes), Spectral analysis (+ raw)}."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from nims.framework.gui.main_window.window import MainWindow
    app = QApplication.instance() or QApplication([])
    mw = MainWindow()
    g: Graph = mw.graph
    d = g.add_node(DataNode())
    d.data = annotate(tone_signal(n_ch=n_ch, seconds=seconds, spikes=True), intervals=[[4.0, 5.0]], channels=[3])
    hp = g.add_node(ProcessorNode("Frequency filter", {"mode": "High-pass", "low": 1.0}))
    spk = g.add_node(ProcessorNode("Spike Detection", {"method": "µV", "mode": "Low", "low": -100.0}))
    clu = g.add_node(ProcessorNode("Spike Clustering", {"n_clusters": 2}))
    sv = g.add_node(ProcessorNode("Signal view"))
    fv = g.add_node(ProcessorNode("Spectral analysis", {"segment": 2.0}))
    g.connect(d, "out", hp, "in")
    g.connect(hp, "out", spk, "in")
    g.connect(spk, "spikes", clu, "spikes")
    g.connect(hp, "out", sv, "in")
    g.connect(clu, "clusters", sv, "spikes")
    g.connect(hp, "out", fv, "in")
    return app, mw, {"data": d, "hp": hp, "signal": sv, "spectral": fv}


def _close(mw, *windows):
    for w in windows:
        w.close()
    mw.live.wait(5000)
    mw.dirty = False
    mw.close()


def test_spectral_viewer_window_params_and_channel_link():
    from nims.framework.gui.windows.channel_link import channel_bus
    app, mw, n = build_pipeline()
    node = n["spectral"]
    w = mw.open_viewer(node)
    try:
        assert type(w).__name__ == "SpectralViewerWindow"
        assert _pump(app, lambda: w._sg is not None), w._status.text()
        assert w._psd.channels == [1, 2, 4, 5, 6, 7, 8]      # bad channel 3 skipped
        assert np.isnan(w._sg.sxx).any()                       # bad interval blank
        assert len(w.band_plot.plotItem.items) == 6
        # channel from another window (legacy channelSelected): every channel is in the output, so the window
        # just draws another one (no recompute of the spectrogram)
        assert 4 in w._sg.channels
        channel_bus.channelSelected.emit(4, None)
        assert node.params.channel == "4" and not w.sg_plot.plotItem.titleLabel.isVisible()
        # the output holds only the chosen channels: the window says when the shown one is not among them
        w.sg_channels.setCurrentText("Chosen channels")
        assert w._sg_form.isRowVisible(w.sg_chosen) and node.params.sg_channels == "Chosen channels"
        item = next(w.sg_chosen.item(i) for i in range(w.sg_chosen.count()) if w.sg_chosen.item(i).data(Qt.UserRole) == "2")
        item.setCheckState(Qt.Checked)
        assert node.params.sg_chosen == "2"
        assert _pump(app, lambda: w._sg.channels == [2])
        title = w.sg_plot.plotItem.titleLabel
        assert title.isVisible() and "not in the spectrogram output" in title.text
        w.sg_channels.setCurrentText("All channels")
        assert _pump(app, lambda: len(w._sg.channels) > 1 and not w.sg_plot.plotItem.titleLabel.isVisible())
        # parameter edits from the panel → params → recompute
        sg = w._sg
        w.sg_plot.setXRange(2.0, 6.0, padding=0)
        w.window_pts.setValue(512)
        assert node.params.window == 512
        assert _pump(app, lambda: w._sg is not sg and len(w._sg.freqs) == 257)
        np.testing.assert_allclose(w.sg_plot.viewRange()[0], [2.0, 6.0], atol=1e-6)
        w.average.setChecked(True)
        assert _pump(app, lambda: w._psd.averaged)
        assert w.last_result["outputs"]["psd"].history[-1]["op"] == "PSD"
        # upstream change → the PSD and the spectrogram both follow
        psd, sg = w._psd, w._sg
        n["hp"].set_params(dataclasses.replace(n["hp"].params, low=100.0))
        assert _pump(app, lambda: w._sg is not sg and w._psd is not psd)
    finally:
        _close(mw, w)


def test_spectrogram_of_every_channel_stays_within_its_memory_budget():
    import nims.modules.processor.spectral.spectral_analysis as sv
    from nims.modules.processor.spectral.spectral_analysis import thin_frames
    x = tone_signal()
    full = run("Spectral analysis", viewer_params(segment=2.0), **{"in": x})["spectrogram"]
    limit = len(full.times) // 3
    thin = thin_frames(full, limit)
    k = int(np.ceil(len(full.times) / limit))                   # frames averaged per group
    assert len(thin.times) <= limit + 1 and thin.sxx.shape[:2] == full.sxx.shape[:2]
    np.testing.assert_allclose(thin.sxx[:, :, 0], full.sxx[:, :, :k].mean(axis=-1), rtol=1e-5)
    budget, sv.SG_BUDGET_MB = sv.SG_BUDGET_MB, 0.05      # a tiny budget: frames get averaged, with a warning
    try:
        with collect() as w:
            small = run("Spectral analysis", viewer_params(segment=2.0, window=300), **{"in": x})["spectrogram"]
    finally:
        sv.SG_BUDGET_MB = budget
    assert small.sxx.nbytes <= 0.05e6 * 1.05 and len(small.times) < len(full.times)
    assert any("frames averaged" in m for m in w.messages)
import os

import numpy as np
from scipy import signal

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.warnings import collect
from nims.framework.datatype import ClusterData, SignalData, SpectrogramData, SpectrumData
from nims.framework.graph.model import ProcessorNode
from nims.modlib.internal.spectral.band_power import band_power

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


def test_psd_and_band_power():
    x = spiky_signal(n_ch=3, seconds=2.0)
    s = run_out("PSD", x, segment=1.0)
    assert isinstance(s, SpectrumData) and s.psd.shape[0] == 3
    f, ref = signal.welch(x.data[1], fs=FS_SPIKY, nperseg=int(FS_SPIKY))
    np.testing.assert_allclose(s.psd[1], ref, rtol=1e-6)
    avg = run_out("PSD", x, segment=1.0, average=True)
    np.testing.assert_allclose(avg.psd[0], s.psd.mean(axis=0), rtol=1e-6)
    assert avg.channels == ["mean"]
    assert band_power(f, ref, 30, 80) > 0


def test_spectrogram():
    x = spiky_signal(n_ch=2, seconds=0.5)
    s = run_out("Spectrogram", x, window=256, overlap=50, channels="2")
    f, t, ref = signal.spectrogram(x.data[1], fs=FS_SPIKY, nperseg=256, noverlap=128)
    assert isinstance(s, SpectrogramData) and s.channels == [2]
    np.testing.assert_allclose(s.sxx[0], ref, rtol=1e-4)
