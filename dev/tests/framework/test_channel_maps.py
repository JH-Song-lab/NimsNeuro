"""Channel maps: model, probeinterface / Kilosort files, project + library list, editor and picker (offscreen Qt)."""
import json
import os
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from nims.framework.datatype.channel_map import (BY_CHANNEL, BY_NAME, HEAD, NIMS_32_8x4, PROBE, PROJECT, ChannelMap,  # noqa: E402
                                                 Contact, auto_map, data_rows, maps_for, row_grid)
from nims.framework.graph import project  # noqa: E402
from nims.framework.graph.serialize import Workspace  # noqa: E402
from nims.framework.io import channel_map_files, channel_map_library, montages  # noqa: E402


def _app():
    return QApplication.instance() or QApplication([])


def _isolated(test):
    """Each test gets its own empty probe library and leaves no current project behind (later tests, e.g. the
    Electrode map, must see the built-in layouts only)."""
    import functools

    @functools.wraps(test)
    def run():
        from nims.framework.gui import project_context
        before = os.environ.get(channel_map_library.ENV)
        os.environ[channel_map_library.ENV] = tempfile.mkdtemp(prefix="nims-probes-")
        try:
            return test()
        finally:
            if before is None:
                os.environ.pop(channel_map_library.ENV, None)
            else:
                os.environ[channel_map_library.ENV] = before
            project_context.set_source(lambda: None)
    return run


def _project():
    from nims.framework.gui import project_context
    root = tempfile.mkdtemp()
    ws = project.create(root, "exp")
    Workspace(path=ws).save()
    project_context.set_source(lambda: ws)
    return ws


# model ------------------------------------------------------------------------------------------------
@_isolated
def test_grid_cells_and_positions():
    lay = ChannelMap("t", rows=2, cols=3, pitch_x=20, pitch_y=50)
    lay.fill("rows", first=1)
    assert lay.grid.tolist() == [[0, 1, 2], [3, 4, 5]]
    assert (lay.contact_of(1).x, lay.contact_of(1).y) == (0, 50) and (lay.contact_of(6).x, lay.contact_of(6).y) == (40, 0)
    lay.fill("columns", first=1, from_bottom=True, snake=True)
    assert lay.grid.tolist() == [[1, 2, 5], [0, 3, 4]]
    lay.set_cell(0, 0, 6)                 # channel 6 leaves its old cell; channel 2 that was there is unplaced
    assert lay.grid[0, 0] == 5 and (lay.grid == 5).sum() == 1 and lay.grid[0, 2] == -1 and 2 not in lay.channels
    lay.swap_cells((0, 0), (1, 1))
    assert lay.grid[1, 1] == 5 and lay.grid[0, 0] == 3
    lay.resize(1, 2)
    assert lay.shape == (1, 2) and all(c.row < 1 and c.col < 2 for c in lay.contacts)
    # the built-in layout still maps channels to data rows like before
    assert row_grid(NIMS_32_8x4, list(range(1, 33)))[7, 0] == 0
    assert row_grid(auto_map(["a", "b", "c"]), ["a", "b", "c"]).ravel().tolist()[:3] == [0, 1, 2]


# files ------------------------------------------------------------------------------------------------
@_isolated
def test_probeinterface_round_trip_and_foreign_files():
    d = tempfile.mkdtemp()
    path = channel_map_files.write(NIMS_32_8x4, os.path.join(d, "nims.json"))
    raw = json.load(open(path, encoding="utf-8"))
    p = raw["probes"][0]
    assert raw["specification"] == "probeinterface" and p["si_units"] == "um" and len(p["contact_positions"]) == 32
    assert p["device_channel_indices"][p["contact_ids"].index("27")] == 26
    back = channel_map_files.read(path)[0]
    assert np.array_equal(back.grid, NIMS_32_8x4.grid) and back.name == NIMS_32_8x4.name and back.path == path
    # a file from SpikeInterface: staggered two-column probe, no NIMS grid → grid from the positions
    pos = [[0, 0], [20, 10], [0, 20], [20, 30]]
    foreign = {"specification": "probeinterface", "version": "0.2.21", "probes": [{
        "ndim": 2, "si_units": "um", "annotations": {"name": "linear4"}, "contact_positions": pos,
        "contact_shapes": ["square"] * 4, "contact_shape_params": [{"width": 12}] * 4,
        "contact_ids": ["e0", "e1", "e2", "e3"], "device_channel_indices": [3, 2, 1, 0]}]}
    fp = os.path.join(d, "foreign.json")
    json.dump(foreign, open(fp, "w"))
    lay = channel_map_files.read(fp)[0]
    assert lay.name == "linear4" and lay.contact_shape == "square" and lay.contact_size == 12
    assert lay.shape == (4, 2) and lay.contact_of(4).row == 3 and lay.contact_of(1).row == 0   # top = highest y
    assert (lay.pitch_x, lay.pitch_y) == (20, 10)
    # Kilosort channel map
    mp = channel_map_files.write(lay, os.path.join(d, "chanMap.mat"))
    ks = channel_map_files.read(mp)[0]
    assert sorted(ks.channels) == [1, 2, 3, 4] and ks.contact_of(4).x == 0 and ks.contact_of(1).y == 30


def _head(match=BY_NAME):
    cs = [Contact(1, 0, 0, 0.0, 80.0, 30.0, "Fz"), Contact(2, 0, 0, 0.0, 0.0, 95.0, "Cz"),
          Contact(3, 0, 0, -70.0, 0.0, 40.0, "C3")]
    return ChannelMap("Three", cs, contact_size=6.0, kind=HEAD, match=match)


def test_head_maps_in_files_and_matched_by_name_or_channel():
    d = tempfile.mkdtemp()
    path = channel_map_files.write(_head(), os.path.join(d, "three.json"))
    p = json.load(open(path, encoding="utf-8"))["probes"][0]
    assert p["ndim"] == 3 and p["si_units"] == "mm" and p["contact_positions"][2] == [-70.0, 0.0, 40.0]
    back = channel_map_files.read(path)[0]
    assert (back.kind, back.match, back.unit) == (HEAD, BY_NAME, "mm") and [c.name for c in back.contacts] == ["Fz", "Cz", "C3"]
    assert (back.contact_of(2).z, back.contact_size) == (95.0, 6.0)
    # a probeinterface file from elsewhere in metres: a head map in mm, matched by channel (no names)
    foreign = {"specification": "probeinterface", "version": "0.2.21", "probes": [{
        "ndim": 3, "si_units": "m", "contact_positions": [[0.01, 0.02, 0.09]], "contact_ids": ["5"]}]}
    json.dump(foreign, open(os.path.join(d, "m.json"), "w"))
    m = channel_map_files.read(os.path.join(d, "m.json"))[0]
    assert (m.kind, m.match, m.channels) == (HEAD, BY_CHANNEL, [5]) and np.allclose([m.contacts[0].x, m.contacts[0].z], [10, 90])
    try:
        channel_map_files.write(back, os.path.join(d, "x.mat"))
        raise AssertionError("a head map was written as a Kilosort channel map")
    except ValueError:
        pass
    # by name: case, the "EEG " prefix and a reference suffix do not matter; ids are not used
    names = ["EEG C3-REF", "ecg", "fz"]
    assert data_rows(back, [7, 8, 9], names) == [2, -1, 0] and back.fits([], names) and not back.fits([1, 2, 3])
    assert data_rows(_head(BY_CHANNEL), [3, 1], None) == [1, -1, 0]
    # head maps are offered only where asked for; the automatic grid only with probe maps
    assert [m.name for m in maps_for([1, 2], extra=[back], names=["Cz"])] == ["NIMS 32ch 8x4", "Auto 1x2"]
    assert [m.name for m in maps_for([1, 2], extra=[back], names=["Cz"], kinds=(HEAD,))] == ["Three"]


def test_head_map_subjects_rodent_and_picture():
    _app()
    from PySide6.QtGui import QColor, QImage
    from nims.framework.datatype.channel_map import MOUSE, OTHER, RAT, top_view
    d = tempfile.mkdtemp()
    rat = ChannelMap("Rat ECoG", [Contact(1, 0, 0, 2.0, -3.5, -0.5, "S1"), Contact(2, 0, 0, -2.0, 2.0, 0.0, "M1")],
                     kind=HEAD, subject=RAT)
    xy, _ = top_view(rat)
    assert xy.tolist() == [[2.0, -3.5], [-2.0, 2.0]]                       # ML / AP drawn as they are
    back = channel_map_files.read(channel_map_files.write(rat, os.path.join(d, "rat.json")))[0]
    assert back.subject == RAT and back.contact_of(1).z == -0.5 and back.image is None
    assert channel_map_files.read(channel_map_files.write(rat.copy(subject=MOUSE), os.path.join(d, "m.json")))[0].subject == MOUSE
    # a map on the user's picture: the picture is copied next to the .json under the same name
    pic = os.path.join(d, "photo of the implant.png")
    img = QImage(40, 20, QImage.Format_RGB32)
    img.fill(QColor("white"))
    assert img.save(pic)
    other = ChannelMap("Implant", [Contact(1, 0, 0, 10.0, 5.0)], kind=HEAD, subject=OTHER, image=pic, image_width=8.0)
    sub = os.path.join(d, "maps")
    os.makedirs(sub)
    path = channel_map_files.write(other, os.path.join(sub, "Implant.json"))
    got = channel_map_files.read(path)[0]
    assert got.subject == OTHER and got.image == os.path.join(sub, "Implant.png") and os.path.isfile(got.image)
    assert got.image_width == 8.0 and other.image == pic                    # the map written is not changed
    from nims.framework.gui.channel_maps.head_outline import picture_item
    item = picture_item(got)
    assert item is not None and (item.width(), item.height()) == (40, 20)
    assert abs(item.mapRectToParent(item.boundingRect()).width() - 8.0) < 1e-9   # 8 mm wide, 4 mm high


def test_standard_montages_and_montage_files():
    std = {m.name: m for m in montages.standard_maps()}
    assert set(std) == set(montages.STANDARD)                     # every listed montage exists in this MNE
    m = std["Standard 10-20"]
    assert (m.kind, m.match, len(m.contacts)) == (HEAD, BY_NAME, 21) and {"Fz", "Cz", "O1"} <= {c.name for c in m.contacts}
    c = m.contacts[0]
    assert 70 < np.linalg.norm([c.x, c.y, c.z]) < 120              # mm on a head, not metres
    assert data_rows(m, [1, 2], ["Cz", "nothing"]).count(0) == 1
    d = tempfile.mkdtemp()
    sfp = os.path.join(d, "cap.sfp")
    with open(sfp, "w") as f:
        f.write("Fz 0 8 3\nCz 0 0 9.5\nC3 -7 0 4\n")
    cap = channel_map_files.read(sfp)[0]
    assert (cap.name, cap.kind, cap.match, cap.path) == ("cap", HEAD, BY_NAME, sfp)
    assert [c.name for c in cap.contacts] == ["Fz", "Cz", "C3"]
    xyz = np.array([[c.x, c.y, c.z] for c in cap.contacts])
    assert np.allclose(xyz / xyz[1, 2], np.array([[0, 8, 3], [0, 0, 9.5], [-7, 0, 4]]) / 9.5)   # shape kept


@_isolated
def test_library_lists_project_then_library_then_built_in():
    ws = _project()
    lib = channel_map_library.library_dir()
    for f in os.listdir(lib):
        os.remove(os.path.join(lib, f))
    channel_map_files.write(NIMS_32_8x4.copy(name="Shared"), os.path.join(lib, "Shared.json"))
    proj = channel_map_library.project_dir(ws, make=True)
    custom = NIMS_32_8x4.copy()
    custom.swap_cells((0, 0), (0, 1))
    channel_map_files.write(custom, os.path.join(proj, "mine.json"))     # a project copy of the built-in name
    lays = channel_map_library.available(ws)
    assert [(l.name, l.origin) for l in lays][:2] == [("NIMS 32ch 8x4", "project"), ("Shared", "library")]
    assert len([l for l in lays if l.name == "NIMS 32ch 8x4"]) == 1 and lays[0].grid[0, 0] == custom.grid[0, 0]
    from nims.framework.gui.channel_maps import maps_for_channels
    names = [l.name for l in maps_for_channels(list(range(1, 33)))]
    assert names[0] == "NIMS 32ch 8x4" and names[-1].startswith("Auto")
    assert [l.name for l in maps_for_channels([101, 102])][:1] == ["Auto 1x2"]   # nothing fits: only Auto


# editor --------------------------------------------------------------------------------------------------
@_isolated
def test_editor_grid_edits_undo_and_save_rules():
    _app()
    from nims.framework.gui.channel_maps import map_bus
    from nims.framework.gui.channel_maps.editor import ChannelMapEditor
    ws = _project()
    got = []
    map_bus.saved.connect(got.append)
    ed = ChannelMapEditor(auto_map(list(range(1, 9))), list(range(1, 9)))
    assert ed.layout.name == "Probe 8ch 3x3" and ed.layout.origin == PROJECT
    ed.rows.setValue(4)
    ed.cols.setValue(2)
    ed.order.setCurrentIndex(1)            # column by column
    ed.fill()
    assert ed.layout.grid.tolist() == [[0, 4], [1, 5], [2, 6], [3, 7]]
    ed.grid.cellsSwapped.emit((0, 0), (3, 1))
    assert ed.layout.grid[0, 0] == 7 and ed.layout.grid[3, 1] == 0
    ed.grid.cellSet.emit(1, 0, 8)          # dropping channel 8 moves it from (0, 0) and replaces channel 2
    assert ed.layout.grid[1, 0] == 7 and ed.layout.grid[0, 0] == -1 and 2 not in ed.layout.channels
    ed.undo()
    assert ed.layout.grid[0, 0] == 7
    ed.redo()
    assert ed.layout.grid[0, 0] == -1
    ed.grid.cellsCleared.emit([(1, 0)])
    assert 8 not in ed.layout.channels and "not placed: 2, 8" in ed.channel_info.text()
    ed.grid.cellSet.emit(0, 0, 8)
    ed.name.setText("Rat A")
    p1 = ed.save()
    assert p1 == os.path.join(project.project_dir(ws), "channel_maps", "Rat A.json") and got[-1] == "Rat A"
    ed.grid.cellsSwapped.emit((0, 0), (0, 1))
    assert ed.save() == p1                  # saving the opened layout again writes over its file
    other = ChannelMapEditor(None, None)
    other.fill()
    other.name.setText("Rat A")
    assert "Rat A (2)" in other.name_note.text()
    assert other.save().endswith("Rat A (2).json") and other.layout.name == "Rat A (2)"
    ed.name.setText("Rat B")                # renaming moves the file
    p2 = ed.save()
    assert p2.endswith("Rat B.json") and not os.path.exists(p1) and os.path.exists(p2)
    ed.to_library.setChecked(True)
    p3 = ed.save()
    assert os.path.dirname(p3) == channel_map_library.library_dir() and os.path.exists(p2)
    other.close()
    ed.close()


@_isolated
def test_editor_head_maps_from_a_standard_montage_and_by_channel():
    _app()
    from nims.framework.gui.channel_maps.editor import ChannelMapEditor
    ws = _project()
    ed = ChannelMapEditor(None, [1, 2, 3], names=["Fz", "Cz", "EEG C3-REF"])
    i = [ed.open_box.itemData(k).name if ed.open_box.itemData(k) else None
         for k in range(ed.open_box.count())].index("Standard 10-20")
    ed._open_index(i)                                      # the standard montage opens as a head map, by name
    assert (ed.layout.kind, ed.layout.match) == (HEAD, BY_NAME) and ed.centre.currentIndex() == 1
    assert ed.head_table.rowCount() == 21 and ed.channel_list.count() == 3
    assert "3 found by name" in ed.channel_info.text()
    row = [ed.layout.contacts[k].name for k in range(21)].index("Cz")
    ed.head_table.item(row, 4).setText("90")              # Z of Cz typed in the table
    assert ed.layout.contacts[row].z == 90.0
    ed.undo()
    assert ed.layout.contacts[row].z != 90.0
    ed.name.setText("My 10-20")
    path = ed.save()
    back = channel_map_files.read(path)[0]
    assert (back.kind, back.match, len(back.contacts)) == (HEAD, BY_NAME, 21) and path.startswith(project.project_dir(ws))
    # a new head map by channel: double-click channels to add them, then type positions
    ed._kind_chosen(ed.kind.findData(PROBE))
    ed._kind_chosen(ed.kind.findData(HEAD))
    assert ed.layout.kind == HEAD and not ed.layout.contacts and ed.layout.match == BY_CHANNEL
    ed._place_from_list(ed.channel_list.item(1))           # channel 2 ("Cz")
    assert [(c.channel, c.name) for c in ed.layout.contacts] == [(2, "Cz")]
    ed.add_electrode()                                     # the next free channel: 1, named after it
    assert [(c.channel, c.name) for c in ed.layout.contacts][-1] == (1, "Fz")
    ed.head_table.selectRow(0)
    ed.remove_electrodes()
    assert [c.channel for c in ed.layout.contacts] == [1]
    # dragging moves an electrode only on a flat map (rat: ML / AP from bregma); the table names the axes
    ed._head_dot_moved(0, 3.0, 4.0)
    assert (ed.layout.contacts[0].x, ed.layout.contacts[0].y) == (0.0, 0.0)          # human: 3D, not dragged
    from nims.framework.datatype.channel_map import RAT
    ed._subject_chosen(ed.subject.findData(RAT))
    assert ed.layout.subject == RAT and ed.head_table.horizontalHeaderItem(2).text() == "ML (mm)"
    ed._head_dot_moved(0, 3.0, 4.0)
    ed._head_dot_done()
    assert (ed.layout.contacts[0].x, ed.layout.contacts[0].y) == (3.0, 4.0)
    ed.undo()
    assert (ed.layout.contacts[0].x, ed.layout.contacts[0].y) == (0.0, 0.0)
    ed.dirty = False
    ed.close()


@_isolated
def test_editor_coordinates_turn_off_grid_following():
    _app()
    from nims.framework.gui.channel_maps.editor import ChannelMapEditor
    _project()
    ed = ChannelMapEditor(NIMS_32_8x4, list(range(1, 33)))
    assert ed.follow and ed.coords.rowCount() == 32
    c27 = ed.layout.contact_of(27)
    row = next(i for i in range(32) if ed.coords.item(i, 0).text() == "27")
    ed.coords.item(row, 3).setText("123.5")
    assert c27.x == 123.5 and not ed.follow and not ed.follow_box.isChecked()
    i = ed.layout.contacts.index(ed.layout.contact_of(1))
    ed._dot_moved(i, 10.4, 20.6)
    ed._dot_done()
    assert (ed.layout.contact_of(1).x, ed.layout.contact_of(1).y) == (10, 21)   # snapped to 1 µm
    ed.undo()
    assert ed.layout.contact_of(1).x == NIMS_32_8x4.contact_of(1).x
    ed.pitch_x.setValue(100)                # positions no longer follow the grid: unchanged
    assert ed.layout.contact_of(27).x == 123.5
    ed.positions_from_grid()
    assert ed.layout.contact_of(27).x == 0
    ed.dirty = False
    ed.close()


@_isolated
def test_picker_shows_what_the_recording_says_first():
    """Nothing chosen yet: the file's positions, else a map placing the channels by electrode name, else the
    automatic grid — a probe preset sharing only channel numbers (NIMS 32ch 8x4 for 1..32) only when chosen."""
    _app()
    from nims.framework.gui.channel_maps import ChannelMapPicker
    p = ChannelMapPicker(kinds=(PROBE, HEAD))
    p.set_channels(list(range(1, 33)))
    assert p.current().name.startswith("Auto") and "NIMS 32ch 8x4" in [m.name for m in p.layouts]
    p = ChannelMapPicker(kinds=(PROBE, HEAD))
    p.set_channels([1, 2, 3], names=["Fz", "Cz", "Pz"])
    assert p.current().match == BY_NAME and p.current().kind == HEAD
    p = ChannelMapPicker(kinds=(PROBE, HEAD))
    p.set_channels([1, 2], electrodes={"1": {"x": 0, "y": 0, "frame": "probe"}, "2": {"x": 0, "y": 20, "frame": "probe"}})
    assert p.current().name == "From the recording"
    p = ChannelMapPicker(automatic=False, none="None")                   # no automatic grid: the "none" entry
    p.set_channels(list(range(1, 33)))
    assert p.current() is None and p.current_name() == "None"
    # the automatic grid stood for "nothing chosen": positions arriving later are shown; a pick stays
    from nims.framework.gui.channel_maps.library import map_bus
    p = ChannelMapPicker()
    p.set_channels([1, 2])
    assert p.current().origin == "auto"
    map_bus.saved.emit("Some map saved elsewhere")                      # still "nothing chosen"
    elec = {"1": {"x": 0, "y": 0, "frame": "probe"}, "2": {"x": 0, "y": 20, "frame": "probe"}}
    p.set_channels([1, 2], electrodes=elec)
    assert p.current().name == "From the recording"
    p.select(next(m.name for m in p.layouts if m.origin == "auto"))
    for _ in range(3):                                                  # chosen by the user: kept every time
        p.set_channels([1, 2], electrodes=elec)
        assert p.current().origin == "auto"
    p = ChannelMapPicker()
    p.set_channels(list(range(1, 33)))
    p.set_channels(list(range(1, 33)), keep="NIMS 32ch 8x4")             # asked for by name: shown
    assert p.current().name == "NIMS 32ch 8x4"
    p = ChannelMapPicker(kinds=(PROBE, HEAD))                            # one name of many matching: not a montage
    p.set_channels(list(range(1, 9)), names=["Cz"] + [f"S{i}" for i in range(7)])
    assert p.current().origin == "auto"
    # a map made in this project comes before the automatic grid (not a preset of the library or built in)
    ws = _project()
    mine = NIMS_32_8x4.copy(name="Our probe", origin=PROJECT)
    channel_map_files.write(mine, os.path.join(channel_map_library.project_dir(ws, make=True), "Our probe.json"))
    p = ChannelMapPicker()
    p.set_channels(list(range(1, 33)))
    assert p.current().name == "Our probe", [m.name for m in p.layouts]
    p = ChannelMapPicker(kinds=(PROBE, HEAD))                            # even when names match a montage
    p.set_channels(list(range(1, 33)), names=[f"A{i}" for i in range(1, 33)])
    assert p.current().name == "Our probe"


@_isolated
def test_picker_follows_saved_layouts():
    _app()
    from nims.framework.gui.channel_maps import ChannelMapPicker
    from nims.modlib.internal.windows.spike_clustering_overview import MeansOverview
    _project()
    grid = MeansOverview(["Mean ± SEM"])
    chans = list(range(101, 109))          # no built-in or library layout has these channels
    grid.set_data(None, chans, {}, "Mean ± SEM")
    picker = grid.picker
    assert picker.current().name == "Auto 3x3" and len(grid.plots) == 9
    ed = picker.open_editor()
    ed.rows.setValue(2)
    ed.cols.setValue(4)
    ed.first.setValue(101)
    ed.fill()
    ed.name.setText("Strip 2x4")
    ed.save()
    assert picker.current().name == "Strip 2x4" and len(grid.plots) == 8   # chosen and redrawn
    other = ChannelMapPicker()
    other.set_channels(chans)
    assert [l.name for l in other.layouts][0] == "Strip 2x4"
    ed.close()
