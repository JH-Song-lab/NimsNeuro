"""GUI (offscreen): Live mode switch, inline parameter editors, live scope windows, dynamic ports,
warning badges, lazy data blocks. Values arrive from the live worker thread, so tests pump events."""
import dataclasses
import os
import tempfile
import time
from dataclasses import dataclass

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QApplication

from nims.core import load_plugins
from nims.core.params import param
from nims.core.registry import PROCESSORS, processor, viewer
from nims.data import SignalData, SpectrumData
from nims.graph import model as M
from nims.graph.serialize import Workspace

APP = QApplication.instance() or QApplication([])
load_plugins()

from nims.gui.main_window import MainWindow  # noqa: E402  (needs the QApplication)
from nims.gui.main_window.block_actions import block_kind  # noqa: E402
from nims.gui.scopes import SCOPES, load_scopes  # noqa: E402

load_scopes()
FS = 1000.0


# --- test-only blocks (hidden from the palette: category starts with "_") --------------
@dataclass
class _GainParams:
    k: float = param(2.0, label="Gain")
    note: str = param("", label="Note")
    flip: bool = param(False, label="Flip")
    mode: str = param("a", label="Mode", choices=["a", "b"])
    extra1: int = param(1, label="Extra 1")
    extra2: int = param(2, label="Extra 2")


@processor("_LiveGain", inputs={"in": SignalData}, outputs={"out": SignalData}, params=_GainParams, category="_test")
def _live_gain(p, **inputs):
    x = inputs["in"]
    return x.derive(x.data * p.k * (-1 if p.flip else 1))


@processor("_LiveConcat", inputs={"in*": SignalData}, outputs={"out": SignalData}, category="_test")
def _live_concat(p, **inputs):
    xs = inputs["in"]
    return xs[0].derive(np.concatenate([x.data for x in xs], axis=1))


@dataclass
class _SplitParams:
    parts: int = param(3, label="Parts", min=1, max=8)


@processor("_LiveSplit", inputs={"in": SignalData}, params=_SplitParams, category="_test",
           outputs_fn=lambda p: {f"out{i + 1}": SignalData for i in range(p.parts)})
def _live_split(p, **inputs):
    x = inputs["in"]
    rows = np.array_split(np.arange(x.n_channels), p.parts)
    return {f"out{i + 1}": x.derive(x.data[r], channels=[x.channels[j] for j in r]) for i, r in enumerate(rows)}


@processor("_LiveWarn", inputs={"in": SignalData}, outputs={"out": SignalData}, category="_test")
def _live_warn(p, **inputs):
    from nims.core.warnings import warn
    warn("channel counts differ")
    return inputs["in"]


@viewer("_LivePeek", inputs={"in": SignalData}, outputs={"out": SignalData}, params=_SplitParams, category="_test")
def _live_peek(p, **inputs):
    return inputs["in"]


# --- helpers -------------------------------------------------------------------------------
def pump(cond=lambda: False, timeout=5.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        APP.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    APP.processEvents()
    return bool(cond())


def _signal_file(tmp, n_ch=4, n=4000, seed=0):
    p = os.path.join(tmp, f"raw{seed}.npz")
    rng = np.random.default_rng(seed)
    SignalData(data=rng.normal(size=(n_ch, n)).astype(np.float32), fs=FS,
               channels=list(range(1, n_ch + 1))).save(p)
    return p


def _window(tmp, n_files=1):
    w = MainWindow()
    w.resize(1400, 860)
    w.show()
    for i in range(n_files):
        w.add_data_files([_signal_file(tmp, seed=i)], QPointF(0, 200 * i))
    data = [n for n in w.graph.nodes.values() if isinstance(n, M.DataNode)]
    return w, data


def _close(w):
    for sw in w.scope_windows():
        sw.close()
    w.dirty = False
    w.live.wait(5000)
    w.close()
    pump(timeout=0.05)


def _scope_spec(name_start):
    return next(s for s in SCOPES if s.name.startswith(name_start))


# --- tests -----------------------------------------------------------------------------------
def test_toolbar_live_switch_status_and_palettes():
    with tempfile.TemporaryDirectory() as tmp:
        w, _ = _window(tmp, 0)
        try:
            assert w.a_live.isCheckable() and w.a_live.isChecked() and w.live.live
            assert "Live" in w.live_status.state.text()
            w.a_live.setChecked(False)
            assert not w.live.live and "off" in w.live_status.state.text()
            w.live.set_live(True)  # changed elsewhere → toolbar follows
            assert w.a_live.isChecked()
            assert set(w.block_menus) == {"processor", "viewer", "editor", "statistics"}
            assert block_kind(PROCESSORS["_LivePeek"]) == "viewer"
            assert block_kind(PROCESSORS["Frequency filter"]) == "processor"
            names = [a.text() for m in w.block_menus["processor"].actions() if m.menu() for a in m.menu().actions()]
            assert "Frequency filter" in names and "_LiveGain" not in names  # "_" categories stay hidden
            assert block_kind(PROCESSORS["Compare two groups"]) == "statistics"
            assert "Compare two groups" not in names  # statistics blocks only in their own menu
            assert "Compare two groups" in [a.text() for a in w.block_menus["statistics"].actions()]
            assert "Cache" in w.live_status.cache.text()
            w.live_status.clear_btn.click()
            assert len(w.live.cache) == 0
        finally:
            _close(w)


def test_inline_editors_edit_params_and_follow_external_changes():
    with tempfile.TemporaryDirectory() as tmp:
        w, (d,) = _window(tmp)
        try:
            g = w.add_processor("_LiveGain", QPointF(300, 0), d)
            item = w.scene.node_items[g.id]
            panel = item.param_panel
            assert panel is not None and item.childItems()  # proxy lives on the block
            assert set(panel.editors) == {"k", "note", "flip", "mode", "extra1", "extra2"}
            # long lists: first MAX_ROWS rows + expander
            assert panel.hidden_count == 2 and not panel.editors["extra2"].isVisibleTo(panel)
            h0 = item.boundingRect().height()
            panel.more.click()
            assert panel.editors["extra2"].isVisibleTo(panel) and item.boundingRect().height() > h0
            # typing → debounced commit
            panel.editors["k"].setValue(5.0)
            assert g.params.k == 2.0 and panel.pending
            assert pump(lambda: g.params.k == 5.0, 2)
            panel.editors["flip"].setChecked(True)  # check box / combo commit immediately
            panel.editors["mode"].setCurrentText("b")
            assert g.params.flip and g.params.mode == "b"
            # changed elsewhere (dialog, viewer window) → editors follow, no feedback loop
            changes = []
            w.graph.listeners.append(lambda ev, **kw: changes.append(ev) if ev == "node_changed" else None)
            g.set_params(dataclasses.replace(g.params, k=7.5, note="hello"))
            pump(timeout=0.4)
            assert panel.editors["k"].value() == 7.5 and panel.editors["note"].text() == "hello"
            assert changes == ["node_changed"] and not panel.pending
            # hide all inline editors (View → Params): text summary instead
            w.a_params.setChecked(False)
            proxy = next(c for c in item.childItems() if c.__class__.__name__ == "ParamProxy")
            assert not proxy.isVisible()
            w.a_params.setChecked(True)
            assert proxy.isVisible()
        finally:
            _close(w)


def test_backspace_in_inline_editor_does_not_delete_block():
    from PySide6.QtTest import QTest
    with tempfile.TemporaryDirectory() as tmp:
        w, (d,) = _window(tmp)
        try:
            g = w.add_processor("_LiveGain", QPointF(300, 0), d)
            item = w.scene.node_items[g.id]
            item.setSelected(True)
            proxy = next(c for c in item.childItems() if c.__class__.__name__ == "ParamProxy")
            w.view.setFocus()
            w.scene.setFocusItem(proxy)
            item.param_panel.editors["note"].setFocus()
            QTest.keyClick(w.view.viewport(), Qt.Key_Backspace)
            QTest.keyClick(w.view.viewport(), Qt.Key_Delete)
            pump(timeout=0.1)
            assert g.id in w.graph.nodes
        finally:
            _close(w)


def test_inline_edit_updates_open_scope_and_live_off_marks_stale():
    with tempfile.TemporaryDirectory() as tmp:
        w, (d,) = _window(tmp)
        try:
            g = w.add_processor("_LiveGain", QPointF(300, 0), d)
            targets = w.scope_targets(g)
            assert [(p, t) for p, t, _ in targets] == [("out", SignalData)] and targets[0][2]
            sw = w.open_scope(g, _scope_spec("Traces"), "out")
            assert pump(lambda: sw.updates >= 1)
            raw = d.data.data
            np.testing.assert_allclose(sw.scope.data.data, raw * 2)
            item = w.scene.node_items[g.id]
            item.param_panel.editors["k"].setValue(3.0)
            assert pump(lambda: sw.updates >= 2 and np.allclose(sw.scope.data.data, raw * 3))
            assert sw.rebuilds == 1  # updated in place
            assert d.state == M.DONE  # live preview loaded the lazy data block
            # Live off: edits mark the window out of date instead of recomputing
            w.a_live.setChecked(False)
            item.param_panel.editors["k"].setValue(4.0)
            assert pump(lambda: sw._refresh.isVisible(), 2)
            assert np.allclose(sw.scope.data.data, raw * 3)
            w.a_live.setChecked(True)  # back on → stale windows recompute
            assert pump(lambda: np.allclose(sw.scope.data.data, raw * 4))
            ram = w.add_sink(M.SinkNode.RAM, QPointF(600, 0), g)
            assert ram.result is None  # live never commits into RAM/Save blocks
        finally:
            _close(w)


def test_two_scope_windows_update_together():
    with tempfile.TemporaryDirectory() as tmp:
        w, (d,) = _window(tmp)
        try:
            g = w.add_processor("_LiveGain", QPointF(300, 0), d)
            ram = w.add_sink(M.SinkNode.RAM, QPointF(600, 0), g)
            a = w.open_scope(g, _scope_spec("Traces"), "out")
            b = w.open_scope(ram, _scope_spec("Channels"), "out")  # downstream RAM block, other scope kind
            assert pump(lambda: a.updates >= 1 and b.updates >= 1)
            assert len(w.scope_windows()) == 2 and len(w.live.subscriptions()) == 2
            g.set_params(dataclasses.replace(g.params, k=-1.0))
            assert pump(lambda: a.updates >= 2 and b.updates >= 2)
            raw = d.data.data
            np.testing.assert_allclose(a.scope.data.data, -raw)
            np.testing.assert_allclose(b.scope.data.data, -raw)
            # the scope on the RAM block filled it; the raw data stays: scope `a` still pulls from it
            np.testing.assert_allclose(ram.result.data, -raw)
            assert ram.state == M.DONE and d.data is not None
            b.close()
            pump(timeout=0.1)
            assert len(w.live.subscriptions()) == 1
        finally:
            _close(w)


def test_scope_below_a_ram_block_fills_it_once_and_unloads_the_file():
    with tempfile.TemporaryDirectory() as tmp:
        w, (d,) = _window(tmp)
        try:
            g = w.add_processor("_LiveGain", QPointF(300, 0), d)
            ram = w.add_sink(M.SinkNode.RAM, QPointF(600, 0), g)
            g2 = w.add_processor("_LiveGain", QPointF(900, 0), ram)
            raw = d.load().data.copy()
            sw = w.open_scope(g2, _scope_spec("Traces"), "out")
            assert pump(lambda: sw.updates >= 1 and ram.state == M.DONE)
            pump(timeout=0.3)
            assert sw.updates == 1  # filling the RAM block did not make the scope draw twice
            assert d.data is None and "filled" in w.log_view.toPlainText()
            np.testing.assert_allclose(ram.result.data, raw * g.params.k)
            g2.set_params(dataclasses.replace(g2.params, k=-1.0))  # below RAM: the file stays unloaded
            assert pump(lambda: sw.updates >= 2) and d.data is None
        finally:
            _close(w)


def test_variadic_and_param_dependent_ports_relayout():
    with tempfile.TemporaryDirectory() as tmp:
        w, (d0, d1) = _window(tmp, 2)
        try:
            c = w.add_processor("_LiveConcat", QPointF(300, 0))
            item = w.scene.node_items[c.id]
            assert list(item.in_ports) == ["in1"]
            h1 = item.body.height()
            w.graph.connect(d0, "out", c, "in1")
            w.graph.connect(d1, "out", c, "in2")
            assert list(item.in_ports) == ["in1", "in2", "in3"] and item.body.height() > h1
            assert len(w.scene.link_items) == 2
            for li in w.scene.link_items.values():  # links end on the (moved) port items
                assert li.dst in item.in_ports.values()
            # outputs that depend on a parameter: 3 → 2 removes a port and its link
            s = w.add_processor("_LiveSplit", QPointF(300, 300), d0)
            sitem = w.scene.node_items[s.id]
            assert list(sitem.out_ports) == ["out1", "out2", "out3"]
            rams = [w.add_sink(M.SinkNode.RAM, QPointF(600, 300 + 120 * i), s, f"out{i + 1}") for i in range(3)]
            assert len(w.graph.output_links(s)) == 3
            sitem.param_panel.editors["parts"].setValue(2)
            assert pump(lambda: list(sitem.out_ports) == ["out1", "out2"], 2)
            assert len(w.graph.output_links(s)) == 2
            assert not any(li.link.dst == rams[2].id for li in w.scene.link_items.values())
            # a scope on a multi-output processor offers every output port
            assert [p for p, _, _ in w.scope_targets(s)] == ["out1", "out2"]
            sw = w.open_scope(s, _scope_spec("Traces"), "out2")
            assert pump(lambda: sw.updates >= 1) and sw.scope.data.n_channels == 2
            assert "[out2]" in sw.windowTitle()
        finally:
            _close(w)


def test_viewer_block_shape_and_warning_badge():
    from nims.gui.canvas.items import ProcessorItem, ViewerItem
    with tempfile.TemporaryDirectory() as tmp:
        w, (d,) = _window(tmp)
        try:
            v = w.add_processor("_LivePeek", QPointF(300, 0), d)
            assert isinstance(w.scene.node_items[v.id], ViewerItem)
            wn = w.add_processor("_LiveWarn", QPointF(300, 250), d)
            item = w.scene.node_items[wn.id]
            assert isinstance(item, ProcessorItem) and not isinstance(item, ViewerItem)
            sw = w.open_scope(wn, _scope_spec("Traces"), "out")
            assert pump(lambda: sw.updates >= 1 and wn.warnings)
            pump(timeout=0.1)
            assert "channel counts differ" in item.toolTip()
            assert item.boundingRect().contains(item.warning_badge_rect())
        finally:
            _close(w)


def test_workspace_open_probes_data_blocks_without_summary():
    with tempfile.TemporaryDirectory() as tmp:
        g = M.Graph()
        d = g.add_node(M.DataNode(path=_signal_file(tmp)))
        ws = Workspace(g, os.path.join(tmp, "w.nimsws"))
        ws.save()
        assert d.cached_summary == {}
        w = MainWindow()
        try:
            w.open_workspace(ws.path)
            d2 = next(n for n in w.graph.nodes.values() if isinstance(n, M.DataNode))
            assert d2.data is None and d2.cached_summary.get("held") == "on disk (loads when needed)"
            assert d2.cached_summary.get("channels") == 4
            assert not w.dirty
        finally:
            _close(w)


def test_scope_update_data_keeps_channel_and_zoom():
    from nims.gui.scopes.spectrum import SpectrumScope
    from nims.gui.scopes.traces import TracesScope
    rng = np.random.default_rng(1)
    freqs = np.linspace(0, 500, 257)
    spec = SpectrumData(freqs=freqs, psd=rng.random((4, 257)) + 1, fs=FS, channels=[1, 2, 3, 4])
    s = SpectrumScope(spec)
    s.picker.set_row(2)
    s.update_data(SpectrumData(freqs=freqs, psd=rng.random((3, 257)) + 1, fs=FS, channels=[2, 3, 4]))
    assert s.picker.current_channel() == 3 and s.picker.combo.count() == 3
    x = SignalData(data=rng.normal(size=(3, 5000)).astype(np.float32), fs=FS, channels=[1, 2, 3])
    t = TracesScope(x)
    t.plot.setXRange(1.0, 2.0, padding=0)
    t.set_spacing(123.0)
    t.update_data(x.derive(x.data * 2))
    (a, b), _ = t.plot.plotItem.getViewBox().viewRange()
    assert abs(a - 1.0) < 1e-6 and abs(b - 2.0) < 1e-6 and t.spacing == 123.0
    t.update_data(x.derive(x.data[:2], channels=[1, 2]))  # channel count changed → rebuilt curves
    assert len(t.items) == 2


def test_every_scope_updates_in_place():
    from nims.data import ClusterData, SpectrogramData, SpikeData
    from nims.gui.scopes.channels import ChannelsScope
    from nims.gui.scopes.clusters import ClustersScope
    from nims.gui.scopes.spectrogram import SpectrogramScope
    from nims.gui.scopes.spike_geometry import SpikeGeometryScope
    from nims.gui.scopes.spike_waveforms import SpikeWaveformsScope
    rng = np.random.default_rng(2)

    def spikes(n, cls=SpikeData, **kw):
        ch = rng.integers(1, 5, n)
        return cls(waveforms=rng.normal(size=(n, 30)).astype(np.float32), spike_channel=ch,
                   peak_index=np.sort(rng.integers(0, 10000, n)), pre=10, post=20, fs=FS,
                   channels=[1, 2, 3, 4], **kw)

    w = SpikeWaveformsScope(spikes(200))
    w.picker.set_row(w.picker.rows[-1])
    keep = w.picker.current_channel()
    w.update_data(spikes(300))
    assert w.picker.current_channel() == keep and w.data.n_spikes == 300

    geo = SpikeGeometryScope(spikes(100))
    geo.select(2)
    geo.update_data(spikes(150))
    assert geo.selected == 2 and geo.data.n_spikes == 150
    assert geo.big_label.text().startswith("Channel 2")

    def clusters(n):
        s = spikes(n, ClusterData)
        s.labels = rng.integers(0, 2, n)
        s.features = rng.normal(size=(n, 2))
        s.metrics = [dict(channel=c, label=k, n=int(((s.spike_channel == c) & (s.labels == k)).sum()),
                          p2p=1.0, iso=1.0, lratio=0.1, sil=0.5) for c in (1, 2, 3, 4) for k in (0, 1)]
        return s
    cl = ClustersScope(clusters(200))
    cl.picker.set_row(1)
    cl.checks[1].setChecked(True)
    cl.update_data(clusters(220))
    assert cl.picker.current_channel() == 2 and cl.checks[1].isChecked()

    sg = SpectrogramData(freqs=np.linspace(0, 500, 33), times=np.linspace(0, 5, 40),
                         sxx=rng.random((3, 33, 40)).astype(np.float32), fs=FS, channels=[1, 2, 3])
    sp = SpectrogramScope(sg)
    sp.picker.set_row(2)
    sp.update_data(SpectrogramData(freqs=sg.freqs, times=sg.times, sxx=sg.sxx * 2, fs=FS, channels=[1, 2, 3]))
    assert sp.picker.current_channel() == 3

    x = SignalData(data=rng.normal(size=(3, 2000)).astype(np.float32), fs=FS, channels=[1, 2, 3])
    c = ChannelsScope(x)
    plots = list(c.plots)
    c.update_data(x.derive(x.data * 3))
    assert c.plots == plots  # same widgets, new curves
    c.update_data(x.derive(x.data[:1], channels=[1]))
    assert len(c.plots) == 1


def test_run_frees_memory_before_finished_ram_blocks():
    with tempfile.TemporaryDirectory() as tmp:
        w, (d,) = _window(tmp)
        try:
            gain = w.graph.add_node(M.ProcessorNode("_LiveGain"))
            ram = w.graph.add_node(M.SinkNode("ram"))
            w.graph.connect(d, "out", gain, "in")
            w.graph.connect(gain, "out", ram, "in")
            logged = []
            log = w.log
            w.log = lambda text: (logged.append(text), log(text))
            w.run_all()
            assert pump(lambda: not w.busy and ram.state == M.DONE, 30)
            assert ram.result is not None and d.data is None  # the raw samples were let go
            assert any(t.startswith("freed ") and "1 data block(s) unloaded" in t for t in logged)
        finally:
            _close(w)
