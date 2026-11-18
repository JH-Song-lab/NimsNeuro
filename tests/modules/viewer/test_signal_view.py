"""Signal view: passes its input through, live updates keep the view."""
import dataclasses
import os
import time

import numpy as np
from scipy import signal

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.datatype import ClusterData, SignalData
from nims.framework.datatype.annotations import annotate
from nims.framework.graph.model import DataNode, Graph, ProcessorNode

load_plugins()
FS = 1000.0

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


def test_signal_viewer_passes_input_through():
    x = tone_signal()
    assert run("Signal view", **{"in": x})["out"] is x
    spec = PROCESSORS["Signal view"]
    assert spec.kind == "view" and spec.icon == "traces" and spec.optional_inputs() == {"spikes"}
    assert set(PROCESSORS["Spectral analysis"].inputs) == {"in"}
    assert set(PROCESSORS["Spectral analysis"].outputs) == {"psd", "spectrogram", "bands"}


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


def test_signal_viewer_window_live_update_keeps_view():
    app, mw, n = build_pipeline()
    w = mw.open_viewer(n["signal"])
    try:
        assert type(w).__name__ == "SignalViewerWindow"
        assert _pump(app, lambda: w.data is not None), w._status.text()
        tr = w.traces
        assert len(tr.curves) == 8 and len(tr.bands) == 8 and len(tr.bad_regions) == 1
        assert len(tr.marks) > 0 and isinstance(w.spikes, ClusterData)
        assert "(bad)" in tr.plot.getAxis("left")._tickLevels[0][2][1]
        first = w.data
        # user zoom / scroll / spacing / selection
        tr.plot.setXRange(6.0, 7.5, padding=0)
        tr.set_spacing(tr.spacing + 500)
        spacing = tr.spacing
        tr._band_clicked(4)
        assert tr.selected_row == 4 and tr.bands[4].selected
        view = tr.plot.viewRange()
        # upstream parameter change → new data arrives, view kept
        hp = n["hp"]
        hp.set_params(dataclasses.replace(hp.params, low=300.0))
        assert _pump(app, lambda: w.data is not first), w._status.text()
        np.testing.assert_allclose(tr.plot.viewRange()[0], view[0], atol=1e-6)
        np.testing.assert_allclose(tr.plot.viewRange()[1], view[1], atol=1e-6)
        assert tr.spacing == spacing and tr.selected_row == 4
        assert tr.curves[0].getOriginalDataset()[1] is not None
        np.testing.assert_allclose(tr.curves[0].getOriginalDataset()[1], w.data.data[0])
        # the µV scale: four labelled lines per channel on the right axis
        assert len(tr.plot.getAxis("right")._tickLevels[0]) == 4 * 8
        # one channel in detail follows a new upstream signal, and the linked channel
        tr.set_single(2)
        second = w.data
        hp.set_params(dataclasses.replace(hp.params, low=200.0))
        assert _pump(app, lambda: w.data is not second)
        assert tr.single_row == 2 and tr.curves[2].isVisible() and not tr.curves[0].isVisible()
        w.on_channel(w.data.channels[5])
        assert tr.single_row == 5
        tr.set_single(None)
        # Spatial 3D tab: 3D view or the PyOpenGL install message
        w.tabs.setCurrentIndex(1)
        assert w.spatial is not None
    finally:
        _close(mw, w)
