"""Help ▸ Examples: every example is built from blocks that exist, its parameters take effect, and it shows what its
notes promise (known answers on the made-up recordings); the app opens one as a new untitled workspace."""
import numpy as np

from nims.framework.core import load_plugins
from nims.framework.graph import examples
from nims.framework.graph import model as M
from nims.framework.graph.engine import Engine

load_plugins()


def _node(ws, name):
    return next(n for n in ws.graph.nodes.values() if isinstance(n, M.ProcessorNode) and n.processor == name)


def _out(ws, name, port):
    return Engine(log=lambda m: None, commit=False).evaluate(ws.graph, _node(ws, name), inputs=False)["outputs"][port]


def test_every_example_uses_existing_blocks_and_its_settings():
    for ex in examples.EXAMPLES:
        ws = ex.build()
        assert ws.path is None and ws.graph.notes, ex.key                  # untitled, with notes
        for n in ws.graph.nodes.values():
            assert n.spec is not None, (ex.key, n.processor)
        for link in ws.graph.links.values():                                # every link joins existing ports
            src, dst = ws.graph.nodes[link.src], ws.graph.nodes[link.dst]
            assert link.src_port in src.outputs() and link.dst_port in dst.inputs(), (ex.key, link)
    ws = examples.build("spikes")
    assert (_node(ws, "Frequency filter").params.low, _node(ws, "Frequency filter").params.high) == (300.0, 3000.0)
    assert _node(examples.build("evoked"), "Events").params.source == "From recording"


def test_spikes_example_finds_the_units():
    ws = examples.build("spikes")
    spikes = _out(ws, "Spike Detection", "spikes")
    per_channel = [int(np.sum(spikes.spike_channel == c)) for c in spikes.channels]
    assert len(per_channel) == 4 and all(120 < n < 220 for n in per_channel)   # 2 units × 8 Hz × 10 s = 160
    clusters = _out(ws, "Spike Clustering", "clusters")
    assert all(len(clusters.cluster_ids(c)) >= 2 for c in clusters.channels)


def test_evoked_example_shows_the_response_at_30_and_80_ms():
    ws = examples.build("evoked")
    epochs = _out(ws, "Epochs", "out")
    assert epochs.data.shape == (59, 4, 1000)                              # one stimulus a second, −0.2…0.8 s
    avg = _out(ws, "Epoch average", "out")
    t, m = avg.time(), avg.data.mean(0)
    assert abs(t[np.argmin(m)] - 0.030) <= 0.005 and m.min() < -20          # 30 µV dip at 30 ms
    assert abs(t[np.argmax(m)] - 0.080) <= 0.005 and m.max() > 10           # peak at 80 ms


def test_spectrum_example_peaks_at_10_hz():
    ws = examples.build("spectrum")
    psd = _out(ws, "Spectral analysis", "psd")
    band = (psd.freqs > 2) & (psd.freqs < 45)
    assert abs(psd.freqs[band][np.argmax(psd.psd.mean(0)[band])] - 10.0) <= 1.0


def test_the_app_opens_an_example_as_a_new_workspace():
    from helpers.qt import close_window, main_window
    w = main_window()
    try:
        assert [a.text() for a in w.examples_menu.actions()] == [e.title for e in examples.EXAMPLES]
        w.examples_menu.actions()[1].trigger()                              # Help ▸ Examples ▸ Evoked response
        assert w.ws.path is None and not w.dirty
        assert {n.processor for n in w.ws.graph.nodes.values()} >= {"Signal generator", "Events", "Epochs",
                                                                     "Epoch average"}
        assert "opened the example 'Evoked response" in w.log_view.toPlainText()
    finally:
        close_window(w)
