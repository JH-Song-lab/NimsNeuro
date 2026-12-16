"""For-each frames: the files loaded on the canvas as the frame's files, and one saved file per recording chosen
without typing a template (Save dialog, blocks moved in / out of a frame, the status table's saved files)."""
import os
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPointF, Qt  # noqa: E402

from nims.framework.graph import foreach as F  # noqa: E402
from nims.framework.graph import model as M  # noqa: E402
from nims.framework.graph import per_file_names as P  # noqa: E402
from nims.framework.graph.foreach_run import check_frame, run_loop  # noqa: E402

from helpers.foreach import loop_graph, write_recs  # noqa: E402
from helpers.qt import close_window as _close, main_window as _window  # noqa: E402


def test_per_file_names_build_parse_and_convert():
    res = os.path.normpath("D:/proj/results")
    cases = [P.PerFileName(P.RESULTS, "", "_filt", False), P.PerFileName(P.NEXT_TO, "", "_filt", False),
             P.PerFileName(P.FOLDER, os.path.normpath("E:/out"), "_spikes", False),
             P.PerFileName(P.RESULTS, "", "_filt", True), P.PerFileName(P.NEXT_TO, "", "clusters", True)]
    for c in cases:
        t = P.build(c, res)
        back = P.parse(t, res)
        assert back is not None, t
        assert (back.where, back.folder, back.own_folder) == (c.where, c.folder, c.own_folder), (t, back)
        expected = P.file_part(c.ending) if c.own_folder else c.ending
        assert back.ending == expected, (t, back)
        assert P.parse(t + ".nwb", res) == back                         # with the writer's extension
    rec = os.path.normpath("D:/rec/day1/rec01.rhs")
    assert P.example(cases[0], rec, res, "nwb") == os.path.join(res, "rec01_filt.nwb")
    assert P.example(cases[1], rec, res, "nwb") == os.path.normpath("D:/rec/day1/rec01_filt.nwb")
    assert P.example(cases[3], rec, res, "nwb") == os.path.join(res, "rec01", "filt.nwb")
    assert P.build(cases[0], None) == ""                                  # no results folder yet
    assert P.parse("{index:02d}_{name}.npz", res) is None                 # another kind of template: kept as text
    assert P.parse("{name}_filt.npz", res).where == P.NEXT_TO             # relative = next to the recording
    fixed = os.path.join(res, "filtered.nwb")
    per = P.to_per_file(fixed)
    assert per == os.path.join(res, "{name}_filtered.nwb") and P.to_fixed(per) == fixed
    assert P.to_per_file(per) == per and P.to_fixed(fixed) == fixed
    assert P.to_fixed(os.path.join("{folder}", "{name}_x.nwb")) == ""      # next to the recordings: no one folder


def test_save_blocks_moved_in_and_out_of_a_frame_and_saved_column():
    with tempfile.TemporaryDirectory() as tmp:
        write_recs(tmp)
        out = os.path.join(tmp, "results")
        g, fr, b = loop_graph(tmp)
        sv = g.add_node(M.SinkNode("save", path=os.path.join(out, "filtered.npz"), pos=(900, 300)))
        notes = []
        F.move_nodes(g, fr.inner, [sv.id], notes)                         # dragged into the frame
        assert sv.path == os.path.join(out, "{name}_filtered.npz") and "one file per recording" in notes[0]
        fr.inner.connect(b["bp"], "out", sv, "in")
        assert check_frame(fr) == []
        fr.workers = 1
        res = run_loop(fr, log=lambda m: None)
        assert [s["status"] for s in res["status"]] == ["done"] * 3
        for i in range(3):
            assert os.path.exists(os.path.join(out, f"rec{i}_filtered.npz"))
        status = res["outputs"]["status"].df
        assert list(status["saved"]) == [os.path.join(out, f"rec{i}_filtered.npz") for i in range(3)]
        # and out again: one file
        F.move_nodes(fr.inner, g, [sv.id], notes)
        assert sv.path == os.path.join(out, "filtered.npz") and "saves one file" in notes[-1]
        # a group with a Save block inside it, wrapped into a frame, also gets per-recording names
        g2 = M.Graph()
        d = g2.add_node(M.DataNode(path=os.path.join(tmp, "rec0.npz"), pos=(0, 0)))
        bp = g2.add_node(M.ProcessorNode("Frequency filter", {"low": 5.0, "high": 100.0, "order": 2}, pos=(200, 0)))
        keep = g2.add_node(M.SinkNode("save", path=os.path.join(out, "bp.npz"), pos=(400, 0)))
        g2.connect(d, "out", bp, "in")
        g2.connect(bp, "out", keep, "in")
        frame, report = F.wrap_in_foreach(g2, [d.id, bp.id, keep.id])
        assert keep.path == os.path.join(out, "{name}_bp.npz") and any("one file per recording" in r for r in report)


def test_save_dialog_inside_a_frame_builds_the_name_from_choices():
    from nims.framework.gui.dialogs.sink_dialog import SinkDialog
    with tempfile.TemporaryDirectory() as tmp:
        recs = write_recs(tmp)
        res = os.path.join(tmp, "results")
        node = M.SinkNode("save")
        dlg = SinkDialog(node, res, loop_files=recs)
        box = dlg.per_file
        assert box is not None and not dlg.name_row.isVisibleTo(dlg)
        dlg.format_combo.setCurrentIndex(dlg.format_combo.findData("NIMS .npz"))
        box.ending.setText("_filt")
        assert dlg.typed_path() == os.path.join(res, "{name}_filt.npz") and dlg.ok.isEnabled()
        assert "rec0 → " + os.path.join(res, "rec0_filt.npz") in dlg.where.text() and "1 more" in dlg.where.text()
        box.where.setCurrentIndex(box.where.findData(P.NEXT_TO))
        box.ending.setText("")                                             # would be named like the recording
        assert not dlg.ok.isEnabled() and "ending" in dlg.note.text()
        box.own_folder.setChecked(True)
        box.ending.setText("filtered")
        assert dlg.ok.isEnabled() and dlg.typed_path() == os.path.join("{folder}", "{name}", "filtered.npz")
        dlg._accept()
        mode, path, title = dlg.values()
        assert mode == M.SinkNode.SAVE and path == os.path.join("{folder}", "{name}", "filtered.npz")
        assert title == "filtered"
        # opening it again shows the same choices
        node.mode, node.path = mode, path
        reopened = SinkDialog(node, res, loop_files=recs)
        assert reopened.per_file.value() == P.PerFileName(P.NEXT_TO, "", "filtered", True)
        # another Save block writing the same files: refused
        clash = SinkDialog(M.SinkNode("save"), res, taken=[path], loop_files=recs)
        clash.per_file.where.setCurrentIndex(clash.per_file.where.findData(P.NEXT_TO))
        clash.per_file.own_folder.setChecked(True)
        clash.per_file.ending.setText("filtered")
        assert not clash.ok.isEnabled() and "Another Save block" in clash.note.text()
        # a template typed another way stays editable as text
        odd = M.SinkNode("save", path="{index:02d}_{name}.npz")
        typed = SinkDialog(odd, res, loop_files=recs)
        assert typed.per_file is None and typed.name_row.isVisibleTo(typed)
        # outside a frame: the ordinary file name
        plain = SinkDialog(M.SinkNode("save"), res)
        assert plain.per_file is None


def test_frame_uses_the_files_loaded_on_the_canvas():
    from nims.framework.gui.dialogs.loaded_files_dialog import LoadedFilesDialog
    with tempfile.TemporaryDirectory() as tmp:
        recs = write_recs(tmp, n=3)
        w = _window()
        try:
            for i, p in enumerate(recs):
                w.graph.add_node(M.DataNode(path=p, pos=(1200.0, 200.0 * i)))
            w.graph.add_node(M.DataNode(path=recs[0], pos=(1500.0, 0.0)))       # the same file twice: listed once
            fr = w.add_foreach(QPointF(0, 0))
            found = w.loaded_files()
            assert [p for _, p in found] == [os.path.normpath(p) for p in recs]
            dlg = LoadedFilesDialog(found)
            assert dlg.paths() == [p for _, p in found]                            # all ticked at first
            dlg.list.item(1).setCheckState(Qt.Unchecked)
            assert dlg.paths() == [found[0][1], found[2][1]] and "2 ticked" in dlg.count.text()
            w.set_frame_files(fr, dlg.paths())
            assert fr.mode == M.ForEachNode.FILES and len(fr.resolved_files()) == 2
            assert fr.current_node().path == found[0][1]                           # the preview: the first one
            again = LoadedFilesDialog(found, fr.files)                             # the frame's files stay ticked
            assert again.paths() == [found[0][1], found[2][1]]
            dlg._set_all(Qt.Unchecked)
            assert dlg.paths() == [] and not dlg.ok.isEnabled()
            # blocks inside a frame are not "loaded files" of the canvas
            inner = fr.inner.add_node(M.DataNode(path=os.path.join(tmp, "rec2.npz"), pos=(100, 100)))
            assert inner.id in fr.inner.nodes and len(w.loaded_files()) == 3
            # a Save block placed inside the frame gets the per-recording choices, with the frame's files
            sv = M.SinkNode("save", pos=(300, 200))
            frame_dlg = w._sink_dialog(sv, fr)
            assert frame_dlg.per_file is not None and frame_dlg.per_file.files == fr.listed_files()
            fr.inner.add_node(sv)
            assert w._sink_dialog(sv).per_file is not None                        # found from where it sits
            outside = w._sink_dialog(M.SinkNode("save"))
            assert outside.per_file is None
        finally:
            _close(w)
