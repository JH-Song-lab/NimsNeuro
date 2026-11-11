"""View blocks and palettes (offscreen GUI).

  * palettes: Processor lists every analysis / processing block by category (Spike Detection under Spike,
    Artifact rejection under Preprocess) and nothing of the Viewer / Data Editor / Statistics categories;
    Editor lists only the blocks that change the data's structure; Viewer lists only view blocks
  * every view block is display-only with a bypass output, opens on the canvas and as a temporary
    View ▸ from a block's right-click menu, and follows live updates
  * a temporary View adds no block and is not saved; the Signal view works as one
  * the legacy signal scopes are gone; saved workspaces with Artifact rejection still load
Values arrive from the live worker thread, so tests pump events.
"""
import os
import tempfile
import time
from dataclasses import dataclass, replace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import numpy as np
import pandas as pd
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QApplication, QMenu

from nims.core import load_plugins
from nims.core.params import param
from nims.core.registry import PROCESSORS, processor
from nims.data import (ClusterData, EpochedData, EventData, SignalData, SpectrogramData, SpectrumData, SpikeData,
                       TableData)
from nims.data.epoch_tfr import EpochTfrData
from nims.graph import model as M
from nims.graph.serialize import Workspace

APP = QApplication.instance() or QApplication([])
load_plugins()

from nims.gui.main_window import MainWindow  # noqa: E402  (needs the QApplication)
from nims.gui.main_window.block_actions import block_kind  # noqa: E402
from nims.gui.views import VIEWS, load_views, views_for  # noqa: E402
from nims.gui.viewers import window_for  # noqa: E402
from nims.viewers.views import VIEW_CATEGORY, is_view_block  # noqa: E402

load_views()
FS = 1000.0
STRUCTURE_EDITORS = {"Channel editor", "Time editor", "Set start time", "Stitch (time)", "Stitch (channels)",
                     "Downsample", "Resample"}


# --- a test-only source block giving every data type (hidden: category starts with "_") ------------------
def _spikes(k: float, cls=SpikeData, **kw):
    rng = np.random.default_rng(0)
    n = 120
    return cls(waveforms=(rng.normal(size=(n, 30)) * k).astype(np.float32), spike_channel=rng.integers(1, 5, n),
               peak_index=np.sort(rng.integers(0, 10000, n)), pre=10, post=20, fs=FS, channels=[1, 2, 3, 4], **kw)


def _clusters(k: float):
    s = _spikes(k, ClusterData)
    rng = np.random.default_rng(1)
    s.labels = rng.integers(0, 2, s.n_spikes)
    s.features = rng.normal(size=(s.n_spikes, 2))
    s.metrics = [dict(channel=c, label=j, n=int(((s.spike_channel == c) & (s.labels == j)).sum()), p2p=1.0, iso=1.0,
                      lratio=0.1, sil=0.5) for c in (1, 2, 3, 4) for j in (0, 1)]
    return s


def _sample(kind: str, k: float):
    rng = np.random.default_rng(2)
    if kind == "signal":
        return SignalData(data=(rng.normal(size=(4, 3000)) * k).astype(np.float32), fs=FS, channels=[1, 2, 3, 4])
    if kind == "epochs":
        return EpochedData(data=(rng.normal(size=(5, 2, 300)) * k).astype(np.float32), fs=FS, channels=[1, 2],
                           t_pre=0.1, epoch_onsets=np.arange(5) + 1.0, epoch_labels=["a", "b"] * 2 + ["a"])
    if kind == "events":
        return EventData(times=np.arange(6) * k + 0.5, labels=["s", "t"] * 3)
    if kind == "spectrum":
        return SpectrumData(freqs=np.linspace(0, 500, 129), psd=rng.random((4, 129)) * k + 1, fs=FS,
                            channels=[1, 2, 3, 4])
    if kind == "spectrogram":
        return SpectrogramData(freqs=np.linspace(0, 500, 33), times=np.linspace(0, 3, 20),
                               sxx=(rng.random((2, 33, 20)) * k + 0.1).astype(np.float32), fs=FS, channels=[1, 2])
    if kind == "tfr":
        f, t = np.linspace(4, 40, 10), np.linspace(-0.1, 0.4, 25)
        return EpochTfrData(freqs=f, times=t, ersp=(rng.random((2, 10, 25)) * k).astype(np.float32),
                            itc=rng.random((2, 10, 25)).astype(np.float32), n_epochs=5, fs=FS, channels=[1, 2])
    if kind == "table":
        return TableData(df=pd.DataFrame({"channel": [1, 2, 3, 4] * 2, "group": ["A"] * 4 + ["B"] * 4,
                                          "value": np.arange(8) * k}))
    if kind == "spikes":
        return _spikes(k)
    if kind == "clusters":
        return _clusters(k)
    raise ValueError(kind)


TYPES = {"signal": SignalData, "epochs": EpochedData, "events": EventData, "spectrum": SpectrumData,
         "spectrogram": SpectrogramData, "tfr": EpochTfrData, "table": TableData, "spikes": SpikeData,
         "clusters": ClusterData}
VIEW_SOURCE = {"Signal view": "signal", "Epochs view": "epochs", "Event view": "events",
               "Spectrum view": "spectrum", "Spectrogram view": "spectrogram", "Time-frequency view": "tfr",
               "Spectrum map view": "spectrum", "Electrode map view": "table", "Table view": "table",
               "Bar / box plot view": "table", "Spike waveform view": "spikes", "Probe spike view": "spikes",
               "Cluster view": "clusters"}


@dataclass
class _SourceParams:
    kind: str = param("signal", label="Kind", choices=list(TYPES))
    k: float = param(1.0, label="Scale")


@processor("_ViewSource", inputs={}, params=_SourceParams, category="_test",
           outputs_fn=lambda p: {"out": TYPES[p.kind]})
def _view_source(p, **inputs):
    return _sample(p.kind, p.k)


# --- helpers ------------------------------------------------------------------------------------------------
def pump(cond=lambda: False, timeout=8.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        APP.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    APP.processEvents()
    return bool(cond())


def _window():
    w = MainWindow()
    w.resize(1400, 860)
    w.show()
    return w


def _close(w):
    for sw in w.view_windows() + list(getattr(w, "_viewer_windows", {}).values()):
        try:
            sw.close()
        except RuntimeError:
            pass
    w.dirty = False
    w.live.wait(5000)
    w.close()
    pump(timeout=0.05)


def _shown(win):
    """The data a view window currently shows (generic view windows and the Signal view both keep .data)."""
    return getattr(win, "data", None)


def _menu_names(menu: QMenu) -> dict:
    """{sub-menu title: [entries]} plus "" for top-level entries."""
    out = {"": []}
    for a in menu.actions():
        if a.menu():
            out[a.text()] = [b.text() for b in a.menu().actions()]
        elif a.text():
            out[""].append(a.text())
    return out


def _view_action(w, node, name):
    """The View ▸ <name> entry of a block's right-click menu."""
    menu = QMenu()
    w._node_menu(menu, node)
    view = next(a.menu() for a in menu.actions() if a.menu() and a.text() == "View")
    return menu, next(a for a in view.actions() if a.text() == name)


# --- palettes ------------------------------------------------------------------------------------------------
def test_palettes_group_blocks_by_what_they_do():
    w = _window()
    try:
        proc = _menu_names(w.block_menus["processor"])
        assert "Spike Detection" in proc["Spike"] and "Spike Clustering" in proc["Spike"]
        assert "Spike Curation" in proc["Spike"] and "Spectral analysis" in proc["Spectral"]
        assert "Artifact rejection" in proc["Preprocess"]
        assert "Frequency filter" in proc["Filter"] and "Signal generator" in proc["Generator"]
        assert not {"Viewer", "Data Editor", "Statistics"} & set(proc)
        every_proc = {n for entries in proc.values() for n in entries}
        assert not every_proc & STRUCTURE_EDITORS and "Signal view" not in every_proc
        assert "_ViewSource" not in every_proc  # "_" categories stay hidden

        editor = _menu_names(w.block_menus["editor"])
        assert set(editor[""]) == STRUCTURE_EDITORS and len(editor) == 1
        viewer = _menu_names(w.block_menus["viewer"])
        assert len(viewer) == 1 and set(viewer[""]) == set(VIEW_SOURCE)
        assert all(is_view_block(PROCESSORS[n]) for n in viewer[""])
        assert "Compare two groups" in _menu_names(w.block_menus["statistics"])[""]

        assert block_kind(PROCESSORS["Artifact rejection"]) == "processor"
        assert block_kind(PROCESSORS["Spike Detection"]) == "processor"
        assert block_kind(PROCESSORS["Signal view"]) == "viewer"
        assert block_kind(PROCESSORS["Downsample"]) == "editor"
    finally:
        _close(w)


def test_view_blocks_are_display_only_with_a_bypass_output():
    views = [s for s in PROCESSORS.values() if s.category == VIEW_CATEGORY]
    assert {s.name for s in views} == set(VIEW_SOURCE)
    for spec in views:
        t = spec.fixed_inputs()["in"]
        assert spec.outputs == {"out": t}, spec.name                 # bypass only
        assert set(spec.fixed_inputs()) - spec.optional_inputs() == {"in"}, spec.name
        data = _sample(VIEW_SOURCE[spec.name], 1.0)
        assert spec.run(spec.params_cls(), {"in": data, "spikes": None})["out"] is data
        cls = window_for(spec)
        assert cls is not None and cls.temporary_ok, spec.name
    assert [s.name for s in views_for(SignalData)] == ["Signal view"]
    assert [s.name for s in views_for(TableData)] == ["Table view", "Bar / box plot view", "Electrode map view"]
    assert [s.name for s in views_for(SpectrumData)] == ["Spectrum view", "Spectrum map view"]
    assert [s.name for s in views_for(SpikeData)] == ["Spike waveform view", "Probe spike view"]
    assert views_for(ClusterData)[0].name == "Cluster view"  # most specific type first
    assert set(VIEWS) == set(VIEW_SOURCE) - {"Signal view"}


def test_legacy_signal_scopes_are_gone():
    import importlib
    from nims.gui.views import VIEWS, load_views, views_for
    load_views()
    assert not {"Traces (all channels)", "Channels (individual)", "Spatial 3D (probe surface)"} & set(VIEWS)
    assert [s.name for s in views_for(SignalData)] == ["Signal view"]       # the one signal view
    for mod in ("nims.gui.scopes.channels", "nims.gui.scopes.spatial_3d", "nims.gui.scopes.scope_window",
                "nims.gui.scopes.registry", "nims.gui.scopes.traces"):
        try:
            importlib.import_module(mod)
        except ImportError:
            continue
        raise AssertionError(f"{mod} should be gone")
    from nims.gui.widgets.auto_spacing import auto_spacing  # helpers the Signal view uses stay
    from nims.gui.widgets.spatial_3d import open_spatial_3d  # noqa: F401
    assert auto_spacing(np.zeros((2, 0))) == 500.0


# --- every view: on the canvas and as a temporary View ------------------------------------------------------
def test_every_view_block_opens_on_the_canvas_and_follows_live_updates():
    w = _window()
    try:
        for i, (name, kind) in enumerate(VIEW_SOURCE.items()):
            src = w.add_processor("_ViewSource", QPointF(0, 200 * i))
            src.set_params(replace(src.params, kind=kind))
            view = w.add_processor(name, QPointF(300, 200 * i), src)
            assert w.graph.input_link(view, "in") is not None, name
            win = w.open_viewer(view)
            assert win is not None and not win.is_temporary, name
            assert pump(lambda: _shown(win) is not None), name
            first = _shown(win)
            assert isinstance(first, TYPES[kind]), name
            src.set_params(replace(src.params, k=2.0))   # upstream change: the window follows (Live mode)
            assert pump(lambda: _shown(win) is not None and _shown(win) is not first), name
            assert "#e53935" not in win._status.styleSheet(), (name, win._status.text())
            assert getattr(win, "rebuilds", 1) == 1, name   # the widget took the new data in place
            win.close()
            pump(timeout=0.02)
    finally:
        _close(w)


def test_every_view_opens_as_a_temporary_view_from_the_right_click_menu():
    w = _window()
    try:
        for i, (name, kind) in enumerate(VIEW_SOURCE.items()):
            src = w.add_processor("_ViewSource", QPointF(0, 200 * i))
            src.set_params(replace(src.params, kind=kind))
            n_nodes, n_links = len(w.graph.nodes), len(w.graph.links)
            _menu, action = _view_action(w, src, name)
            action.trigger()
            win = w.view_windows()[-1]
            assert win.is_temporary and win.followed_node is src and win.node.graph is None, name
            assert (len(w.graph.nodes), len(w.graph.links)) == (n_nodes, n_links), name  # no block added
            assert pump(lambda: _shown(win) is not None), name
            first = _shown(win)
            assert isinstance(first, TYPES[kind]) and name in win.windowTitle(), name
            src.set_params(replace(src.params, k=3.0))
            assert pump(lambda: _shown(win) is not first), name
            win.close()
            pump(timeout=0.02)
        assert not w.view_windows()
    finally:
        _close(w)


def test_temporary_view_is_not_saved_and_offers_only_views():
    with tempfile.TemporaryDirectory() as tmp:
        w = _window()
        try:
            src = w.add_processor("_ViewSource", QPointF(0, 0))
            src.set_params(replace(src.params, kind="table"))
            menu, _ = _view_action(w, src, "Table view")
            view_entries = _menu_names(menu)["View"]
            assert view_entries == ["Table view", "Bar / box plot view", "Electrode map view"]  # view blocks only
            win = w.open_view(src, "Bar / box plot view")
            assert pump(lambda: _shown(win) is not None)
            path = os.path.join(tmp, "w.nimsws")
            w.ws.path = path
            w.save_workspace()
            text = open(path, encoding="utf-8").read()
            assert "Bar / box plot view" not in text and "_ViewSource" in text
            back = Workspace.load(path)
            assert [n.processor for n in back.graph.nodes.values()] == ["_ViewSource"]
            # the toolbar's View ▾ lists the same views for the selected block
            w.scene.clearSelection()
            w.scene.node_items[src.id].setSelected(True)
            w._fill_view_menu()
            assert [a.text() for a in w.view_on_menu.actions()] == view_entries
            w.scene.clearSelection()
            w._fill_view_menu()
            assert not w.view_on_menu.actions()[0].isEnabled()
        finally:
            _close(w)


def test_signal_viewer_as_a_temporary_view_on_a_data_block_and_a_multi_output_block():
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "raw.npz")
        rng = np.random.default_rng(0)
        SignalData(data=rng.normal(size=(4, 4000)).astype(np.float32), fs=FS, channels=[1, 2, 3, 4]).save(p)
        w = _window()
        try:
            w.add_data_files([p], QPointF(0, 0))
            d = next(n for n in w.graph.nodes.values() if isinstance(n, M.DataNode))
            _menu, action = _view_action(w, d, "Signal view")
            action.trigger()
            win = w.view_windows()[-1]
            assert pump(lambda: win.data is not None)
            assert win.data.n_channels == 4 and win.traces.data is win.data
            assert win.spikes is None and win.windowTitle() == f"{d.title} — Signal view"
            # a block with several outputs: one sub-menu per port, the title names the port
            ed = w.add_processor("Channel editor", QPointF(300, 0), d)
            outs = list(ed.outputs())
            win2 = w.open_view(ed, "Signal view", outs[0])
            assert pump(lambda: win2.data is not None)
            assert len(w.graph.nodes) == 2
            # right-click on a link: View ▸ only what flows through it
            menu = QMenu()
            w._view_menu(menu, ed, port=outs[0])
            view = next(a.menu() for a in menu.actions() if a.menu() and a.text() == "View")
            assert [a.text() for a in view.actions()] == ["Signal view"]
        finally:
            _close(w)


def test_temporary_view_follows_its_block_back_after_undo():
    w = _window()
    try:
        src = w.add_processor("_ViewSource", QPointF(0, 0))
        w.flush_history()
        win = w.open_view(src, "Signal view")
        assert pump(lambda: win.data is not None)
        w.scene.clearSelection()
        w.scene.node_items[src.id].setSelected(True)
        w.delete_selected()
        w.flush_history()
        assert pump(lambda: "deleted" in win._status.text())
        w.undo()
        first = win.data
        restored = w.graph.nodes[src.id]
        restored.set_params(replace(restored.params, k=5.0))
        assert pump(lambda: win.data is not first and np.abs(win.data.data).max() > 5)
    finally:
        _close(w)


# --- old workspaces ----------------------------------------------------------------------------------------
def test_saved_workspace_with_artifact_rejection_loads():
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "raw.npz")
        SignalData(data=np.zeros((2, 1000), np.float32), fs=FS, channels=[1, 2]).save(p)
        g = M.Graph()
        d = g.add_node(M.DataNode(path=p))
        a = g.add_node(M.ProcessorNode("Artifact rejection"))
        old = g.add_node(M.ProcessorNode("Artifact rejection (manual)"))
        g.connect(d, "out", a, "in")
        g.connect(a, "out", old, "in")
        path = os.path.join(tmp, "old.nimsws")
        Workspace(g, path).save()
        back = Workspace.load(path)
        names = sorted(n.processor for n in back.graph.nodes.values() if isinstance(n, M.ProcessorNode))
        assert names == ["Artifact rejection", "Artifact rejection"]
        spec = PROCESSORS["Artifact rejection"]
        assert spec.category == "Preprocess" and block_kind(spec) == "processor" and spec.window
        w = _window()
        try:
            w.open_workspace(path)
            blocks = [n for n in w.graph.nodes.values() if isinstance(n, M.ProcessorNode)]
            assert len(blocks) == 2 and all(n.spec is not None and not n.error for n in blocks)
            assert len(w.graph.links) == 2
        finally:
            _close(w)
