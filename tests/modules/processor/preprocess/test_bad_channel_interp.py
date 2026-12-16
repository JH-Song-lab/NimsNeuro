"""Bad channel interpolation: from adjacent ids or from electrode positions (a chosen channel map, the file's
positions, a built-in map of exactly the channels), and its window (which map, what was used)."""
import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.warnings import collect
from nims.framework.datatype import SignalData

load_plugins()
FS = 1000.0


def run(name, inputs, **params):
    spec = PROCESSORS[name]
    with collect() as w:
        out = spec.run(spec.params_cls(**params), inputs)
    return out, w.messages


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
    """A built-in probe map is one preset among others: used only when chosen (kept in the block); its grid gives
    the 4 (8 with diagonals) electrodes around the bad one. Channels 1..32 alone are not taken for it."""
    from nims.framework.datatype.channel_map import NIMS_32_8x4
    from nims.modules.processor.preprocess.bad_channel_interp import map_to_text
    rng = np.random.default_rng(1)
    data = rng.normal(size=(32, 300))
    x = SignalData(data=data, fs=FS, channels=list(range(1, 33)), bad_channels=[23])   # grid number 22
    out, _ = run("Bad channel interpolation", {"in": x})
    assert np.allclose(out["out"].data[22], (data[21] + data[23]) / 2, atol=1e-5)       # no positions: ids
    assert out["out"].history[-1]["layout"] == "channel ids"
    chosen = map_to_text(NIMS_32_8x4)
    r, c = [int(v[0]) for v in np.nonzero(NIMS_32_8x4.grid == 22)]
    for diagonals in (False, True):
        out, _ = run("Bad channel interpolation", {"in": x}, channel_map=chosen, diagonals=diagonals)
        nb = [NIMS_32_8x4.grid[r + dr, c + dc] for dr in (-1, 0, 1) for dc in (-1, 0, 1)
              if (dr or dc) and (diagonals or not (dr and dc)) and 0 <= r + dr < 8 and 0 <= c + dc < 4]
        assert np.allclose(out["out"].data[22], data[nb].mean(axis=0), atol=1e-5), diagonals
        assert out["out"].history[-1]["layout"] == NIMS_32_8x4.name
    out, _ = run("Bad channel interpolation", {"in": x}, neighbours="Adjacent channel ids", channel_map=chosen)
    assert np.allclose(out["out"].data[22], (data[21] + data[23]) / 2, atol=1e-5)


def test_neighbours_from_positions_in_odd_layouts():
    """Each electrode's neighbours are those within 1.1 × (1.5 × with diagonals) of its own nearest electrode, so
    no electrode is left alone: a head (the ring around Cz), a wider gap, electrodes at the same place."""
    from nims.framework.gui.channel_maps.library import all_maps
    from nims.modules.processor.preprocess.bad_channel_interp import position_neighbours, row_positions
    head = next(m for m in all_maps(standard=True) if m.name == "Standard 10-20")
    names = [c.name for c in head.contacts]
    x = SignalData(data=np.zeros((len(names), 10)), fs=FS, channels=list(range(1, len(names) + 1)),
                   channel_names=names)
    pos, _ = row_positions(head, x)
    near = position_neighbours(pos, False)
    assert all(near[r] for r in pos)                                                    # nobody alone
    assert sorted(names[k] for k in near[names.index("Cz")]) == ["C3", "C4", "Fz", "Pz"]
    pt = lambda *v: np.array(v, float)                                                   # noqa: E731
    gap = {0: pt(0, 0, 0), 1: pt(0, 20, 0), 2: pt(0, 40, 0), 3: pt(0, 60, 0), 4: pt(0, 100, 0)}
    assert position_neighbours(gap, False)[4] == [3]                                     # 40 µm away: still next
    same = {0: pt(0, 0, 0), 1: pt(0, 0, 0), 2: pt(0, 20, 0), 3: pt(0, 20, 0)}
    assert position_neighbours(same, False)[0] == [1, 2, 3]                              # 1 there, 2 and 3 next
    assert position_neighbours({0: pt(0, 0, 0)}, False) == {}                            # one placed: use the ids


def test_settings_saved_before_and_no_bad_channels():
    """The neighbours choice saved under its former name still means positions; with no bad channel the step
    does not hold the map's text either, and the window still gets the positions to draw."""
    from nims.framework.core.block_plot import plot_of
    from nims.framework.core.params import from_dict
    spec = PROCESSORS["Bad channel interpolation"]
    p = from_dict(spec.params_cls, {"neighbours": "Probe layout if known, else channel ids"})
    assert p.neighbours == "Electrode positions if known, else channel ids"
    _, _, x = linear_probe()
    import dataclasses
    clean = dataclasses.replace(x, bad_channels=[])
    out, warns = run("Bad channel interpolation", {"in": clean}, channel_map="")
    step = out["out"].history[-1]
    assert "channel_map" not in step and step["interpolated"] == [] and any("No bad channels" in w for w in warns)
    assert plot_of(out["out"]).positions and plot_of(out["out"]).bad == []


def linear_probe():
    """6 channels on one shank (ids not in depth order); channel 5 has no position in the file."""
    rng = np.random.default_rng(2)
    data = rng.normal(size=(6, 300))
    depth = {1: 0.0, 4: 20.0, 2: 40.0, 6: 60.0, 3: 80.0, 5: 100.0}                       # µm along the shank
    electrodes = {str(c): {"x": 0.0, "y": y, "frame": "probe"} for c, y in depth.items() if c != 5}
    return data, depth, SignalData(data=data, fs=FS, channels=[1, 2, 3, 4, 5, 6], bad_channels=[2, 5],
                                   electrodes=electrodes)


def test_bad_channel_interp_from_the_recordings_positions():
    """The neighbours are the electrodes next to the bad one on the probe, not the ids next to it; a bad channel the
    map does not place uses the ids (with a warning)."""
    data, _, x = linear_probe()
    out, warns = run("Bad channel interpolation", {"in": x})
    assert np.allclose(out["out"].data[1], (data[3] + data[5]) / 2, atol=1e-5)          # 4 and 6 sit next to 2
    assert np.allclose(out["out"].data[4], (data[3] + data[5]) / 2, atol=1e-5)          # 5: not placed: ids 4, 6
    assert any("not on the channel map" in w for w in warns), warns
    assert out["out"].history[-1]["layout"] == "From the recording"


def test_bad_channel_interp_with_a_chosen_map():
    """A map chosen in the window is kept in the block (positions included) and wins over the file's positions."""
    from nims.framework.datatype.channel_map import ChannelMap, Contact
    from nims.modules.processor.preprocess.bad_channel_interp import map_from_text, map_to_text
    data, depth, x = linear_probe()
    flipped = ChannelMap("Two columns", [Contact(c, 0, 0, 0.0 if c <= 3 else 30.0, 20.0 * ((c - 1) % 3))
                                         for c in range(1, 7)])          # 1 2 3 | 4 5 6, side by side
    text = map_to_text(flipped)
    back = map_from_text(text)
    assert [(c.channel, c.x, c.y) for c in back.contacts] == [(c.channel, c.x, c.y) for c in flipped.contacts]
    out, _ = run("Bad channel interpolation", {"in": x}, channel_map=text)
    # channel 2 (0, 20): 1 and 3 above / below, 5 beside is bad -> 1, 3; channel 5 (30, 20): 4, 6 (2 is bad)
    assert np.allclose(out["out"].data[1], (data[0] + data[2]) / 2, atol=1e-5)
    assert np.allclose(out["out"].data[4], (data[3] + data[5]) / 2, atol=1e-5)
    assert out["out"].history[-1]["layout"] == "Two columns"
    assert out["out"].history[-1]["neighbours_used"] == {"2": [1, 3], "5": [4, 6]}
    assert "channel_map" not in out["out"].history[-1]


# --- the window ---------------------------------------------------------------------------------------------
import os  # noqa: E402
import time  # noqa: E402

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

from PySide6.QtCore import QPointF  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from nims.framework.graph import model as M  # noqa: E402

APP = QApplication.instance() or QApplication([])
from nims.framework.gui.main_window import MainWindow  # noqa: E402


def pump(cond=lambda: False, timeout=5.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        APP.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    APP.processEvents()
    return bool(cond())


def open_window(x):
    w = MainWindow()
    w.resize(1200, 800)
    w.show()
    d = w.graph.add_node(M.DataNode())
    d.data = x
    node = w.add_processor("Bad channel interpolation", QPointF(250, 0))
    w.graph.connect(d, "out", node, "in")
    w.on_double_click(node)
    return w, node, w._viewer_windows[node.id]


def close(w, win):
    win.close()
    w.dirty = False
    w.live.wait(5000)
    w.close()
    pump(timeout=0.05)


def choose(picker, name):
    """Pick a map in the list as the user does (activated, not only the current index)."""
    picker.select(name)
    picker.combo.activated.emit(picker.combo.currentIndex())


def test_bad_channel_interp_window_chooses_the_map():
    """The list always shows the map the block computes with (the file's positions first, "None" without any, the
    kept map itself when the library's is gone), never the automatic grid; only the user's pick changes the block;
    the drawing gets the positions, the bad channels and the neighbours used."""
    import dataclasses
    from nims.framework.gui.channel_maps.library import map_bus
    _, _, x = linear_probe()
    w, node, win = open_window(x)
    try:
        assert type(win).__name__ == "BadChannelInterpWindow"
        picker = win.picker
        assert pump(lambda: win.view is not None and picker.layouts, 30)
        assert picker.current_name() == "From the recording" and node.params.channel_map == ""
        assert not any(m.origin == "auto" for m in picker.layouts) and not win.row_visible("channel_map")
        assert win.view.used == {1: [3, 5], 4: [3, 5]} and set(win.view.positions) == {0, 1, 2, 3, 5}
        assert "not on the map: 5" in win.legend.text()
        # choose another map: kept in the block (with its positions), the block computes with it
        choose(picker, "NIMS 32ch 8x4")
        assert '"NIMS 32ch 8x4"' in node.params.channel_map
        assert pump(lambda: win.view is not None and win.view.map_name == "NIMS 32ch 8x4", 30)
        assert pump(lambda: picker.current_name() == "NIMS 32ch 8x4")
        # a map saved elsewhere: the list is refreshed, the block keeps its map
        kept = node.params.channel_map
        map_bus.saved.emit("Some other map")
        pump(timeout=0.2)
        assert node.params.channel_map == kept and picker.current_name() == "NIMS 32ch 8x4"
        # changed from outside the window (block face, undo): the list follows
        node.set_params(dataclasses.replace(node.params, channel_map=""))
        assert pump(lambda: picker.current_name() == "From the recording")
        choose(picker, "NIMS 32ch 8x4")
        # the map only matters with "Electrode positions": the list is off with adjacent ids
        win.set_params(neighbours="Adjacent channel ids")
        assert not picker.isEnabled()
        win.set_params(neighbours="Electrode positions if known, else channel ids")
        assert picker.isEnabled()
        # channels the kept map does not fit any more: the list shows the kept map, not something else
        rng = np.random.default_rng(0)
        z = SignalData(data=rng.normal(size=(5, 300)), fs=FS, channels=[101, 102, 103, 104, 105], bad_channels=[103])
        win.on_inputs({"in": z})
        assert picker.current_name() == "NIMS 32ch 8x4 (kept in this block)" and node.params.channel_map == kept
        # nothing kept and no positions (1..32 too: a probe preset is only used when chosen): "None"
        node.set_params(dataclasses.replace(node.params, channel_map=""))
        y = SignalData(data=rng.normal(size=(32, 300)), fs=FS, channels=list(range(1, 33)), bad_channels=[23])
        win.on_inputs({"in": y})
        assert pump(lambda: picker.current() is None and picker.combo.itemText(0) == "None (adjacent channel ids)")
        assert node.params.channel_map == ""                                        # filling the list chose nothing
        win.on_inputs({"in": x})
        assert pump(lambda: picker.current_name() == "From the recording")
        win.on_outputs({"out": run("Bad channel interpolation", {"in": dataclasses.replace(x, bad_channels=[])})[0]["out"]})
        assert win.info.text().startswith("No bad channels")
    finally:
        close(w, win)


def test_edit_the_map_kept_in_the_block():
    """Edit… on a kept map no longer in the library opens it under its own name with its grid; saving it puts the
    edited map in the block. Another editor saving meanwhile changes nothing. Undo to other places of the same
    name: the list shows those."""
    import dataclasses
    import tempfile
    from nims.framework.datatype.channel_map import ChannelMap
    from nims.framework.gui.channel_maps.editor import ChannelMapEditor
    from nims.framework.io import channel_map_library
    from nims.modules.processor.preprocess.bad_channel_interp import map_from_text, map_to_text
    before = os.environ.get(channel_map_library.ENV)
    os.environ[channel_map_library.ENV] = tempfile.mkdtemp(prefix="nims-probes-")
    strip = ChannelMap.from_grid("Strip 3x2", np.array([[0, 3], [1, 4], [2, 5]]))
    _, _, x = linear_probe()
    w, node, win = open_window(x)
    eds = []
    try:
        picker = win.picker
        win.set_params(channel_map=map_to_text(strip))                       # kept, not in any library
        assert pump(lambda: picker.current_name() == "Strip 3x2 (kept in this block)")
        ed = picker.open_editor()
        eds.append(ed)
        assert ed.layout.name == "Strip 3x2" and (ed.layout.rows, ed.layout.cols) == (3, 2)
        assert sorted((c.row, c.col) for c in ed.layout.contacts) == [(r, c) for r in range(3) for c in range(2)]
        ed.layout.contacts[0].x = 500.0
        ed.to_library.setChecked(True)
        assert ed.save()
        assert pump(lambda: picker.current_name() == "Strip 3x2")
        assert map_from_text(node.params.channel_map).contacts[0].x == 500.0 and win._kept_copy is None
        # another editor (not opened here) saves a map: the block keeps its own
        kept = node.params.channel_map
        other = ChannelMapEditor(ChannelMap.from_grid("Other 1x6", np.array([[0, 1, 2, 3, 4, 5]])), list(x.channels))
        eds.append(other)
        picker.open_editor()                                                 # ours is open too
        other.to_library.setChecked(True)
        assert other.save()
        pump(timeout=0.2)
        assert node.params.channel_map == kept and picker.current_name() == "Strip 3x2"
        # the same name with other places (e.g. undo): the list shows the block's version
        node.set_params(dataclasses.replace(node.params, channel_map=map_to_text(strip)))
        assert pump(lambda: picker.current_name() == "Strip 3x2 (kept in this block)")
        assert win._kept_copy.contacts[0].x == strip.contacts[0].x
    finally:
        for e in eds:
            e.dirty = False
            e.close()
        close(w, win)
        if before is None:
            os.environ.pop(channel_map_library.ENV, None)
        else:
            os.environ[channel_map_library.ENV] = before
