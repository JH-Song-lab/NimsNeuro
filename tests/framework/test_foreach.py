"""For-each-file loop frame: model, serialization, parallel runs (worker processes), Save name templates,
failing files, preview evaluation, undo, and the canvas frame (offscreen GUI, pumped with timeouts)."""
import json
import os
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import numpy as np
import pandas as pd
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QApplication

from nims.framework.core import load_plugins
from nims.framework.datatype import SignalData, TableData
from nims.framework.graph import foreach as F
from nims.framework.graph import model as M
from nims.framework.graph.engine import Engine
from nims.framework.graph.foreach_run import check_frame, process_file, run_loop
from nims.framework.graph.history import History
from nims.framework.graph.serialize import Workspace
from nims.framework.graph.template import group_from_template, template_dict

APP = QApplication.instance() or QApplication([])
load_plugins()

from nims.framework.gui.main_window import MainWindow  # noqa: E402  (needs the QApplication)
from helpers.foreach import loop_graph, write_recs  # noqa: E402

FS = 1000.0
BP = {"low": 5.0, "high": 100.0, "order": 2}
MEASURE = {"start": 0.5, "end": 2.0}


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


def single_file_table(path):
    """The same measurement on one file with an ordinary pipeline (no frame)."""
    g = M.Graph()
    d = g.add_node(M.DataNode(path=path))
    bp = g.add_node(M.ProcessorNode("Frequency filter", dict(BP)))
    ms = g.add_node(M.ProcessorNode("Measure", dict(MEASURE)))
    ram = g.add_node(M.SinkNode("ram"))
    g.connect(d, "out", bp, "in")
    g.connect(bp, "out", ms, "signal")
    g.connect(ms, "out", ram, "in")
    assert not Engine(log=lambda m: None).run(g)
    return ram.result


def ids_of(g):
    return {n.id for n in g.iter_all()}


# --- model ------------------------------------------------------------------------------------
def test_model_ports_serialization_and_template_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        paths = write_recs(tmp)
        g, fr, b = loop_graph(tmp, save="{name}_filt.npz")
        assert fr.resolved_files() == [os.path.normpath(p) for p in paths]
        assert fr.preview == os.path.normpath(paths[0]) and b["cur"].path == fr.preview
        assert set(fr.outputs()) == {"table", "status"} and fr.inputs() == {}
        # a table-only loop output: a signal is refused with a hint
        reason = fr.inner.can_connect(b["bp"], "out", fr.output_nodes()[0], "in")
        assert reason and "Only tables" in reason
        fr.workers = 3
        ws_path = os.path.join(tmp, "ws.nimsws")
        Workspace(g, ws_path).save()
        raw = json.load(open(ws_path, encoding="utf-8"))
        fd = next(n for n in raw["graph"]["nodes"] if n["type"] == "foreach")
        assert not os.path.isabs(fd["pattern"])                         # stored relative to the workspace
        sink = next(n for n in fd["inner"]["nodes"] if n["type"] == "sink")
        assert sink["path"] == "{name}_filt.npz"                        # templates are kept as typed
        g2 = Workspace.load(ws_path).graph
        fr2 = next(n for n in g2.nodes.values() if isinstance(n, M.ForEachNode))
        assert fr2.resolved_files() == fr.resolved_files() and fr2.workers == 3
        assert tuple(fr2.size) == tuple(fr.size) and fr2.preview == fr.preview
        assert fr2.current_node().path == fr.preview
        assert {n.type_name for n in fr2.inner.nodes.values()} == {"foreach_file", "foreach_output", "processor", "sink"}
        assert len(fr2.inner.links) == len(fr.inner.links)
        sv2 = next(n for n in fr2.inner.nodes.values() if isinstance(n, M.SinkNode))
        assert sv2.state != M.MISSING                                   # a template is not a missing file
        # template: same structure, fresh ids, placed at a new position
        copy = group_from_template(json.loads(json.dumps(template_dict(fr))), pos=(500, 300))
        assert isinstance(copy, M.ForEachNode) and copy.pos == (500, 300)
        assert not (ids_of(copy.inner) & ids_of(fr.inner))
        assert sorted(n.type_name for n in copy.inner.nodes.values()) == sorted(
            n.type_name for n in fr.inner.nodes.values())
        cur_c = copy.current_node()
        assert cur_c.pos[0] - copy.pos[0] == b["cur"].pos[0] - fr.pos[0]  # inner blocks moved with it
        assert copy.resolved_files() == fr.resolved_files()
        # fingerprint: follows files and inner pipeline, not the core count
        eng = Engine(log=lambda m: None)
        fp = eng.fingerprint(g, fr)
        fr.workers = 1
        assert eng.fingerprint(g, fr) == fp
        b["bp"].set_params(type(b["bp"].params)(**{**BP, "high": 90.0}))
        fp2 = eng.fingerprint(g, fr)
        assert fp2 != fp
        os.utime(paths[1], ns=(time.time_ns(), time.time_ns() + 5 * 10 ** 9))
        assert eng.fingerprint(g, fr) != fp2


def test_parallel_run_matches_single_file_runs():
    with tempfile.TemporaryDirectory() as tmp:
        paths = write_recs(tmp)
        g, fr, _ = loop_graph(tmp)
        ram = g.add_node(M.SinkNode("ram", pos=(900, 0)))
        g.connect(fr, "table", ram, "in")
        fr.workers = 2
        lines = []
        errors = Engine(log=lines.append).run(g)
        assert not errors, errors
        assert fr.state == M.DONE and fr.progress == (3, 3)
        assert any("on 2 core(s)" in m for m in lines)
        expected = TableData.concat([single_file_table(p) for p in paths], key="file",
                                    keys=["rec0", "rec1", "rec2"])
        got = ram.result
        assert got.columns[0] == "file" and got.n_rows == expected.n_rows
        pd.testing.assert_frame_equal(got.df, expected.df, check_dtype=False)
        status = fr.result["status"].df
        assert list(status.columns) == ["file", "status", "error", "seconds", "saved", "path"]
        assert list(status["status"]) == ["done"] * 3 and list(status["file"]) == ["rec0", "rec1", "rec2"]
        # current result: Run again does not re-run the loop
        lines.clear()
        assert not Engine(log=lines.append).run(g)
        assert not any("For each file" in m for m in lines)


def test_save_blocks_write_one_file_per_recording():
    with tempfile.TemporaryDirectory() as tmp:
        write_recs(tmp)
        g, fr, b = loop_graph(tmp, save="{name}_filt.npz")
        sv2 = fr.inner.add_node(M.SinkNode("save", path=os.path.join("{folder}", "out", "{index:02d}_{name}.npz")))
        fr.inner.connect(b["bp"], "out", sv2, "in")
        fr.workers = 1  # in-process (no pool)
        res = run_loop(fr, log=lambda m: None)
        assert [s["status"] for s in res["status"]] == ["done"] * 3
        for i in range(3):
            assert os.path.exists(os.path.join(tmp, f"rec{i}_filt.npz"))
            assert os.path.exists(os.path.join(tmp, "out", f"{i + 1:02d}_rec{i}.npz"))
        saved = res["results"][0]["saved"]
        assert len(saved) == 2 and any(s.endswith("rec0_filt.npz") for s in saved)
        x = M.DataNode(path=os.path.join(tmp, "rec1_filt.npz")).load()
        assert isinstance(x, SignalData) and x.n_channels == 3
        # the frame's own outputs are never picked up by its "*.npz" pattern
        assert [os.path.basename(f) for f in fr.resolved_files()] == ["rec0.npz", "rec1.npz", "rec2.npz"]
        # a Save block without placeholder would overwrite one file: refused before running
        bad = fr.inner.add_node(M.SinkNode("save", path=os.path.join(tmp, "all.npz")))
        fr.inner.connect(b["bp"], "out", bad, "in")
        problems = check_frame(fr)
        assert problems and "each recording's file" in problems[0]
        try:
            run_loop(fr, log=lambda m: None)
            raise AssertionError("expected ValueError")
        except ValueError as e:
            assert "each recording's file" in str(e)


def test_stop_reaches_the_blocks_of_an_in_process_file():
    """One core (or Keep on disk): the loop runs in the app; Stop stops the file being processed, not only
    between files (it used to finish the current file first)."""
    with tempfile.TemporaryDirectory() as tmp:
        write_recs(tmp)
        g, fr, _ = loop_graph(tmp)
        fr.workers = 1
        calls = []

        def stop_after_the_first_check():          # the loop asks once before file 1, then the blocks ask
            calls.append(1)
            return len(calls) > 1

        res = run_loop(fr, log=lambda m: None, should_cancel=stop_after_the_first_check)
        assert res["cancelled"] and len(calls) > 1
        assert [s["status"] for s in res["status"]] == ["cancelled"] * 3 and not res["results"]


CRASH_BLOCK = '''
import os
from dataclasses import dataclass
from nims.api import SignalData, param, processor

@dataclass
class P:
    k: float = param(1.0, label="k")

@processor("FE crash on 4 channels", inputs={"in": SignalData}, outputs={"out": SignalData}, params=P)
def run(p, **inputs):
    """Stops its process (as running out of memory does) on a 4-channel recording."""
    if inputs["in"].n_channels == 4:
        os._exit(3)
    return inputs["in"]
'''


SLOW_BLOCKS = '''
import time
from dataclasses import dataclass
from nims.api import SignalData, param, processor, progress

@dataclass
class P:
    seconds: float = param(30.0, label="Seconds")

@processor("FE slow, checks Stop", inputs={"in": SignalData}, outputs={"out": SignalData}, params=P)
def slow(p, **inputs):
    """Works for `seconds`, reporting its progress (where Stop is seen)."""
    for i in range(int(p.seconds * 20)):
        progress(i, p.seconds * 20)
        time.sleep(0.05)
    return inputs["in"]

@processor("FE slow, never checks", inputs={"in": SignalData}, outputs={"out": SignalData}, params=P)
def deaf(p, **inputs):
    """Works for `seconds` without ever reporting its progress."""
    time.sleep(p.seconds)
    return inputs["in"]
'''


def test_stop_reaches_the_blocks_in_the_worker_processes():
    """Stop on a run of 2 workers: the files being processed stop at their blocks' next check (status cancelled)
    within a few seconds; a block that never checks is ended after the grace time; nothing is saved half way."""
    from nims.framework.core import user_modules
    from nims.framework.graph import foreach_run
    proj = tempfile.mkdtemp()
    os.makedirs(os.path.join(proj, "processor", "filter"))
    with open(os.path.join(proj, "processor", "filter", "fe_slow.py"), "w", encoding="utf-8") as f:
        f.write(SLOW_BLOCKS)
    try:
        user_modules.approve_files(user_modules.unapproved_files(proj))   # this PC's user wrote them
        user_modules.load_project(proj)
        for block in ("FE slow, checks Stop", "FE slow, never checks"):
            with tempfile.TemporaryDirectory() as tmp:
                write_recs(tmp, n=4)
                g, fr, b = loop_graph(tmp, save=os.path.join("{folder}", "out", "{name}.npz"))
                slow = fr.inner.add_node(M.ProcessorNode(block, {"seconds": 30.0}))
                fr.inner.disconnect(fr.inner.input_link(b["bp"], "in"))
                fr.inner.connect(b["cur"], "out", slow, "in")
                fr.inner.connect(slow, "out", b["bp"], "in")
                started = time.time()
                stop_at = started + 6.0   # the workers have started (spawned, modules loaded) and are working
                res = run_loop(fr, workers=2, log=lambda m: None, should_cancel=lambda: time.time() > stop_at)
                took = time.time() - stop_at
                assert res["cancelled"] and took < foreach_run.STOP_GRACE_S + 5, (block, took)
                assert [s["status"] for s in res["status"]] == ["cancelled"] * 4, (block, res["status"])
                out = os.path.join(tmp, "out")
                assert not os.path.exists(out) or not os.listdir(out), os.listdir(out)
                returned = [r["status"] for r in res["results"].values()]
                if block == "FE slow, checks Stop":   # stopped at the next check: the workers said so themselves
                    assert took < 2.5 and len(returned) >= 2 and set(returned) == {"cancelled"}, (took, returned)
                else:                                  # never checked: ended after the grace time
                    assert returned == [] and took >= foreach_run.STOP_GRACE_S - 0.5, (took, returned)
    finally:
        user_modules.load_project(None)
        user_modules.take_messages()


def test_a_dying_worker_fails_only_its_own_file():
    """A worker process that dies breaks the pool; the unfinished files go again one at a time, so only the file
    that kills its process is failed (all the others used to fail with "worker failed")."""
    from nims.framework.core import user_modules
    proj = tempfile.mkdtemp()
    os.makedirs(os.path.join(proj, "processor", "filter"))
    with open(os.path.join(proj, "processor", "filter", "fe_crash.py"), "w", encoding="utf-8") as f:
        f.write(CRASH_BLOCK)
    try:
        user_modules.approve_files(user_modules.unapproved_files(proj))   # this PC's user wrote them
        user_modules.load_project(proj)
        with tempfile.TemporaryDirectory() as tmp:
            write_recs(tmp, n=4)
            SignalData(data=np.zeros((4, 4000), np.float32), fs=FS, channels=[1, 2, 3, 4]).save(
                os.path.join(tmp, "rec1b.npz"))
            g, fr, b = loop_graph(tmp)
            crash = fr.inner.add_node(M.ProcessorNode("FE crash on 4 channels", {}))
            fr.inner.disconnect(fr.inner.input_link(b["bp"], "in"))
            fr.inner.connect(b["cur"], "out", crash, "in")
            fr.inner.connect(crash, "out", b["bp"], "in")
            lines = []
            res = run_loop(fr, workers=3, log=lines.append)
            by_file = {s["file"]: s for s in res["status"]}
            assert by_file["rec1b"]["status"] == "error" and "stopped" in by_file["rec1b"]["error"]
            assert [by_file[f"rec{i}"]["status"] for i in range(4)] == ["done"] * 4, res["status"]
            assert sorted(set(res["outputs"]["table"].df["file"])) == ["rec0", "rec1", "rec2", "rec3"]
            assert any("one at a time" in m for m in lines)
    finally:
        user_modules.load_project(None)
        user_modules.take_messages()


def test_failing_file_is_reported_while_others_succeed():
    with tempfile.TemporaryDirectory() as tmp:
        write_recs(tmp)
        with open(os.path.join(tmp, "rec1b_broken.npz"), "wb") as f:
            f.write(b"this is not a recording")
        g, fr, _ = loop_graph(tmp)
        fr.set_preview(os.path.join(tmp, "rec0.npz"))
        fr.workers = 2
        errors = Engine(log=lambda m: None).run(g)
        assert not errors, errors  # a failing file is not a failing block
        status = fr.result["status"].df.set_index("file")
        assert status.loc["rec1b_broken", "status"] == "error"
        assert status.loc["rec1b_broken", "error"]
        assert (status.drop(index="rec1b_broken")["status"] == "done").all()
        table = fr.result["table"].df
        assert sorted(set(table["file"])) == ["rec0", "rec1", "rec2"]
        assert fr.state == M.DONE and fr.warnings and "1 of 4" in fr.warnings[0]
        # the worker entry point never raises
        out = process_file({"inner": fr.inner.to_dict(), "path": os.path.join(tmp, "missing.npz"), "index": 9,
                            "name": "missing"})
        assert out["status"] == "error" and out["error"] and out["tables"] == {}


def test_preview_evaluation_and_frame_outputs():
    with tempfile.TemporaryDirectory() as tmp:
        paths = write_recs(tmp)
        g, fr, b = loop_graph(tmp, save="{name}_filt.npz")
        prev = Engine(log=lambda m: None, commit=False)
        r0 = prev.evaluate(g, b["ms"])["outputs"]["out"]
        pd.testing.assert_frame_equal(r0.df, single_file_table(paths[0]).df)
        # the frame in preview mode: the preview file's rows only (with the file column)
        out = prev.evaluate(g, fr)["outputs"]
        assert list(out["table"].df["file"].unique()) == ["rec0"] and out["status"].df["status"][0] == "preview"
        # blocks after the frame (cached by fingerprint) also follow the preview file until the loop has run
        from nims.framework.graph.cache import OutputCache
        live = Engine(log=lambda m: None, commit=False, cache=OutputCache())
        summ = g.add_node(M.ProcessorNode("Descriptive summary", pos=(900, 0)))
        g.connect(fr, "table", summ, next(iter(summ.inputs())))
        s0 = live.evaluate(g, summ)["inputs"]
        assert list(next(iter(s0.values())).df["file"].unique()) == ["rec0"]
        # another preview file: blocks inside follow it
        fr.set_preview(paths[2])
        s2 = live.evaluate(g, summ)["inputs"]
        assert list(next(iter(s2.values())).df["file"].unique()) == ["rec2"]
        assert b["cur"].path == os.path.normpath(paths[2])
        r2 = prev.evaluate(g, b["ms"])["outputs"]["out"]
        pd.testing.assert_frame_equal(r2.df, single_file_table(paths[2]).df)
        assert not os.path.exists(os.path.join(tmp, "rec2_filt.npz"))  # preview never writes
        # running a Save block inside the frame (Run selected) writes the preview file's name
        assert not Engine(log=lambda m: None).run(g, [b["sv"]])
        assert os.path.exists(os.path.join(tmp, "rec2_filt.npz"))
        assert b["sv"].path == "{name}_filt.npz"  # the template itself is unchanged
        # after a loop run the frame outputs the stacked result
        fr.workers = 1
        assert not Engine(log=lambda m: None).run(g, [fr])
        assert sorted(prev.evaluate(g, fr)["outputs"]["table"].df["file"].unique()) == ["rec0", "rec1", "rec2"]
        # a change inside makes the result out of date
        b["ms"].set_params(type(b["ms"].params)(**{**MEASURE, "end": 1.5}))
        assert fr.state == M.STALE
        assert list(prev.evaluate(g, fr)["outputs"]["table"].df["file"].unique()) == ["rec2"]


def test_wrap_move_and_undo_redo():
    with tempfile.TemporaryDirectory() as tmp:
        paths = write_recs(tmp)
        g = M.Graph()
        d = g.add_node(M.DataNode(path=paths[1], pos=(0, 0)))
        bp = g.add_node(M.ProcessorNode("Frequency filter", dict(BP), pos=(250, 0)))
        ms = g.add_node(M.ProcessorNode("Measure", dict(MEASURE), pos=(450, 0)))
        ram = g.add_node(M.SinkNode("ram", pos=(900, 0)))
        sm = g.add_node(M.ProcessorNode("Smooth", pos=(250, 300)))
        g.connect(d, "out", bp, "in")
        g.connect(bp, "out", ms, "signal")
        g.connect(ms, "out", ram, "in")
        g.connect(bp, "out", sm, "in")
        h = History(g)
        g.listeners.append(h)
        before = h.states[0].key
        fr, report = F.wrap_in_foreach(g, {d.id, bp.id, ms.id})
        assert set(g.nodes) == {fr.id, ram.id, sm.id}
        assert fr.pattern == os.path.join(tmp, "*.npz") and fr.preview == os.path.normpath(paths[1])
        assert len(report) == 1 and "Smooth" in report[0]          # signal link leaving the frame: removed
        cur = fr.current_node()
        assert fr.inner.output_links(cur)[0].dst == bp.id          # the data block became Current file
        assert [(l.src_port, l.dst) for l in g.links.values()] == [("table", ram.id)]
        assert h.record()
        fr.set_source(mode=M.ForEachNode.FILES, files=paths[:2])
        fr.set_workers(2)
        assert h.record()
        lost = F.move_out(fr, [ms.id])                             # Measure leaves the frame
        assert ms.graph is g and len(lost) == 2                    # filter->Measure, Measure->Loop output
        assert h.record()
        h.undo()
        assert ms.graph is fr.inner and fr.inner.input_link(ms, "signal") is not None
        h.undo()
        assert fr.mode == M.ForEachNode.PATTERN and fr.workers == 0
        h.undo()
        assert h.states[h.index].key == before
        assert set(g.nodes) == {d.id, bp.id, ms.id, ram.id, sm.id} and g.nodes[d.id] is d  # same objects back
        assert g.input_link(bp, "in").src == d.id
        h.redo()
        h.redo()
        assert fr.graph is g and fr.mode == M.ForEachNode.FILES and len(fr.resolved_files()) == 2
        assert fr.current_node() is cur
        # remove the frame, keep the blocks: Current file -> data block of the preview file
        ids = F.remove_frame(g, fr)
        assert fr.id not in g.nodes and bp.id in ids and ms.id in ids
        data = next(n for n in g.nodes.values() if type(n) is M.DataNode)
        assert data.path == os.path.normpath(paths[1]) and g.input_link(bp, "in").src == data.id
        assert g.input_link(ram, "in").src == ms.id


# --- GUI (offscreen) -----------------------------------------------------------------------------
def _window():
    w = MainWindow()
    w.resize(1500, 900)
    w.show()
    return w


def _close(w):
    if w.busy:
        w.stop_run()
        pump(lambda: not w.busy, 30)
    w.dirty = False
    w.live.wait(5000)
    w.close()
    pump(timeout=0.05)


def test_gui_wrap_run_in_background_and_undo():
    with tempfile.TemporaryDirectory() as tmp:
        paths = write_recs(tmp)
        w = _window()
        try:
            w.add_data_files([paths[0]], QPointF(0, 0))
            d = next(n for n in w.graph.nodes.values() if isinstance(n, M.DataNode))
            bp = w.add_processor("Frequency filter", QPointF(300, 0), after=d)
            bp.set_params(type(bp.params)(**BP))
            ms = w.add_processor("Measure", QPointF(520, 0))
            ms.set_params(type(ms.params)(**MEASURE))
            w.graph.connect(bp, "out", ms, "signal")
            ram = w.add_sink(M.SinkNode.RAM, QPointF(900, 0), after=ms)
            w.flush_history()
            n_steps = w.history.index
            w.scene.clearSelection()
            for n in (d, bp, ms):
                w.scene.node_items[n.id].setSelected(True)
            fr = w.wrap_selected_in_foreach()
            w.flush_history()
            assert w.history.index == n_steps + 1
            # the blocks inside are ordinary items of the same canvas
            item = w.scene.node_items[fr.id]
            for n in fr.inner.nodes.values():
                assert n.id in w.scene.node_items and item.frame_rect().contains(
                    w.scene.node_items[n.id].sceneBoundingRect().center())
            assert ram.graph is w.graph and not item.frame_rect().intersects(w.scene.node_items[ram.id].sceneBoundingRect())
            assert set(item.out_ports) == {"table", "status"} and item.header.count.text() == "3 files"
            item.header.cores.setValue(2)                       # header widget edits the block
            assert fr.workers == 2
            # run (worker processes) without blocking the GUI
            w.run_frame(fr)
            assert w.busy
            pump(lambda: item.header.run.text().startswith("■") or not w.busy, 30)
            ticks = [0]
            ok = pump(lambda: (ticks.__setitem__(0, ticks[0] + 1) or not w.busy), 120)
            assert ok, "loop run did not finish"
            assert ticks[0] > 3                                   # the event loop kept running
            assert fr.state == M.DONE and fr.progress == (3, 3)
            assert item.header.run.text().startswith("▶")
            w.run_all()
            assert pump(lambda: not w.busy, 60)
            assert ram.result is not None and sorted(ram.result.df["file"].unique()) == ["rec0", "rec1", "rec2"]
            # undo the wrapping: blocks back on the canvas, frame items gone
            w.flush_history()
            while w.history.index > n_steps:
                w.undo()
            assert fr.id not in w.graph.nodes and fr.id not in w.scene.node_items
            assert {d.id, bp.id, ms.id, ram.id} <= set(w.graph.nodes) and d.id in w.scene.node_items
            assert w.graph.input_link(ms, "signal").src == bp.id
            w.redo()
            assert fr.id in w.scene.node_items and bp.id in w.scene.node_items and bp.graph is fr.inner
        finally:
            _close(w)


def test_gui_membership_by_geometry_and_links_across():
    with tempfile.TemporaryDirectory() as tmp:
        write_recs(tmp)
        w = _window()
        try:
            fr = w.add_foreach(QPointF(0, 0))
            assert isinstance(fr, M.ForEachNode) and fr.current_node() is not None
            w.set_frame_pattern(fr, os.path.join(tmp, "*.npz"))
            assert len(fr.resolved_files()) == 3 and fr.current_node().path.endswith("rec0.npz")
            item = w.scene.node_items[fr.id]
            # placing a block inside the frame's rectangle puts it in the frame
            bp = w.add_processor("Frequency filter", QPointF(220, 120))
            assert bp.graph is fr.inner
            fr.inner.connect(fr.current_node(), "out", bp, "in")
            out = w.add_processor("Measure", QPointF(fr.size[0] + 300, 400))
            assert out.graph is w.graph
            # drag the outside block into the frame (as a mouse release would report)
            oi = w.scene.node_items[out.id]
            oi.setPos(QPointF(460, 120))
            w.scene.moved.emit()
            assert out.graph is fr.inner and out.id in w.scene.node_items
            fr.inner.connect(bp, "out", out, "signal")
            # and out again: the link that would cross the border is removed
            w.scene.node_items[out.id].setPos(QPointF(item.frame_rect().right() + 200, 500))
            w.scene.moved.emit()
            assert out.graph is w.graph and fr.inner.input_link(out, "signal") is None
            # Current file never leaves its frame
            ci = w.scene.node_items[fr.current_node().id]
            ci.setPos(QPointF(item.frame_rect().right() + 400, 0))
            w.scene.moved.emit()
            assert fr.current_node().graph is fr.inner
            assert item.frame_rect().contains(ci.sceneBoundingRect().center())  # the frame grew to keep it
            # a link drawn from inside to outside becomes a Loop output (tables only)
            ms = w.add_processor("Measure", QPointF(460, 120))
            assert ms.graph is fr.inner
            fr.inner.connect(bp, "out", ms, "signal")
            w.scene._connect_across(bp, "out", out, "signal")        # a signal: refused
            assert w.graph.input_link(out, "signal") is None
            stats = w.add_processor("Descriptive summary", QPointF(item.frame_rect().right() + 200, 100))
            port = next(iter(stats.inputs()))
            w.scene._connect_across(ms, "out", stats, port)
            link = w.graph.input_link(stats, port)
            assert link is not None and link.src == fr.id
            lo = next(o for o in fr.output_nodes() if o.name == link.src_port)
            assert fr.inner.input_link(lo, "in").src == ms.id
            # links into a frame are refused
            msgs = []
            w.scene.message.connect(msgs.append)
            w.scene._connect_across(stats, "out", ms, "signal")
            assert msgs and "cannot enter" in msgs[-1]
            # moving the frame moves the blocks inside it
            before = w.scene.node_items[bp.id].pos()
            item.setPos(item.pos() + QPointF(100, 50))
            assert w.scene.node_items[bp.id].pos() == before + QPointF(100, 50) and bp.pos[0] == before.x() + 100
            # the live preview inside the frame works like for normal blocks
            got = []
            w.live.subscribe(ms, on_result=got.append, on_error=lambda m: got.append(m))
            assert pump(lambda: bool(got), 30)
            assert isinstance(got[-1], dict) and isinstance(got[-1]["outputs"]["out"], TableData)
        finally:
            _close(w)


def test_gui_frame_header_click_selects_the_frame_and_delete_removes_it():
    """A click on the header's title or empty space selects the frame and Delete removes it (the header widget
    takes focus, but only a box being typed into keeps the keys); Backspace in the cores box edits the box."""
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from helpers.qt import close_window, main_window, pump

    def click_delete(w, fr, where):
        hdr = w.scene.node_items[fr.id]._header
        panel = hdr.widget()
        panel.layout().activate()
        if where == "title":
            local = panel.title.geometry().center()
        elif where == "gap":
            y = panel.title.geometry().center().y()
            local = next(QPoint(x, y) for x in range(panel.width() - 1, 0, -1) if panel.childAt(QPoint(x, y)) is None
                         and panel.childAt(QPoint(x - 4, y)) is not None)
        else:
            local = panel.cores.geometry().center()
        vp = w.view.mapFromScene(hdr.mapToScene(QPointF(local)))
        QTest.mouseClick(w.view.viewport(), Qt.LeftButton, Qt.NoModifier, vp)
        pump(timeout=0.05)
        selected = w.scene.selectedItems()
        QTest.keyClick(w.view.viewport(), Qt.Key_Backspace if where == "cores" else Qt.Key_Delete)
        pump(timeout=0.05)
        # this test fails now and then (cause unknown): say what the click did
        state = f"{where}: selected {[type(i).__name__ for i in selected]}, focus {APP.focusWidget()}, click at {vp}"
        return fr.id not in w.ws.graph.nodes, state

    with tempfile.TemporaryDirectory() as tmp:
        write_recs(tmp, n=2)
        for where, deleted in (("title", True), ("gap", True), ("cores", False)):
            w = main_window()
            try:
                fr = F.new_frame(w.ws.graph, pos=(0, 0), pattern=os.path.join(tmp, "*.npz"))
                w.view.fit_all()
                pump(timeout=0.1)
                gone, state = click_delete(w, fr, where)
                assert gone is deleted, state
            finally:
                close_window(w)
