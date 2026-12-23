"""Parameter sweep of a For-each frame: runs = files × values, each run computed with its value (known answers),
the value column in the tables, Save blocks writing one file per value, saving / undo, problems, the Sweep form."""
import os
import tempfile
from dataclasses import dataclass

import numpy as np
import pandas as pd

from helpers.foreach import BP, loop_graph, write_recs
from nims.framework.core.params import param
from nims.framework.core.registry import processor
from nims.framework.datatype import SignalData, TableData
from nims.framework.graph import foreach as F
from nims.framework.graph import model as M
from nims.framework.graph.engine import Engine
from nims.framework.graph.foreach_run import check_frame, run_loop
from nims.framework.graph.graph import Graph
from nims.framework.graph.history import _update_foreach
from nims.framework.graph.nodes.foreach_node import sweep_fields


@dataclass
class GainParams:
    k: float = param(1.0, label="Gain")
    n: int = param(1, label="Repeats", min=1)
    sign: str = param("+", label="Sign", choices=["+", "-"])
    flip: bool = param(False, label="Flip")
    note: str = param("", label="Note")                       # free text: not sweepable
    hidden: float = param(0.0, label="Hidden", hidden=True)   # hidden: not sweepable


@processor("_SweepGain", inputs={"in": SignalData}, outputs={"out": SignalData}, params=GainParams, category="_test")
def _gain(p, **inputs):
    x = inputs["in"]
    k = p.k * (-1 if p.sign == "-" else 1) * (-1 if p.flip else 1) * p.n
    return x.derive(x.data * k)


@processor("_MeanTable", inputs={"in": SignalData}, outputs={"out": TableData}, category="_test")
def _mean_table(p, **inputs):
    return TableData.from_records([{"mean": float(np.mean(inputs["in"].data))}])


def _gain_frame(folder):
    g = M.Graph()
    fr = F.new_frame(g, pos=(0, 0), pattern=os.path.join(folder, "*.npz"))
    gain = fr.inner.add_node(M.ProcessorNode("_SweepGain", pos=(220, 120)))
    mean = fr.inner.add_node(M.ProcessorNode("_MeanTable", pos=(440, 120)))
    fr.inner.connect(fr.current_node(), "out", gain, "in")
    fr.inner.connect(gain, "out", mean, "in")
    fr.inner.connect(mean, "out", fr.output_nodes()[0], "in")
    fr.workers = 1   # in-process: the test blocks are not in worker processes
    return g, fr, gain


def _file_means(paths):
    return [float(np.mean(M.DataNode(path=p).load().data)) for p in paths]


def test_runs_are_files_times_values_each_with_its_value():
    with tempfile.TemporaryDirectory() as tmp:
        paths = write_recs(tmp, n=2)
        g, fr, gain = _gain_frame(tmp)
        assert [f.name for f in sweep_fields(gain)] == ["k", "n", "sign", "flip"]
        fr.set_sweep(gain.id, "k", [2.0, 3.0, 0.5])
        assert fr.runs_text() == "2 files × 3 values = 6 runs"
        res = run_loop(fr, log=lambda m: None)
        col = "_SweepGain: Gain"
        df = res["outputs"]["table"].df
        assert list(df.columns) == ["file", col, "mean"] and len(df) == 6
        means = _file_means(paths)
        for i, name in enumerate(["rec0", "rec1"]):
            for k in (2.0, 3.0, 0.5):
                row = df[(df["file"] == name) & (df[col] == k)]
                assert np.isclose(row["mean"].iloc[0], k * means[i], rtol=1e-5)
        status = res["outputs"]["status"].df
        assert list(status.columns[:2]) == ["file", col] and list(status["status"]) == ["done"] * 6
        assert gain.params.k == 1.0                                   # the block keeps its own value
        # an int and a list of choices sweep too (typed like the parameter)
        fr.set_sweep(gain.id, "sign", ["+", "-"])
        df = run_loop(fr, log=lambda m: None)["outputs"]["table"].df
        assert np.allclose(df.sort_values(["file", "_SweepGain: Sign"])["mean"],
                           [means[0], -means[0], means[1], -means[1]], rtol=1e-5)
        fr.set_sweep(gain.id, "n", [2.0, 3.0])
        df = run_loop(fr, log=lambda m: None)["outputs"]["table"].df
        assert list(df["_SweepGain: Repeats"]) == [2, 3, 2, 3]


def test_parallel_sweep_matches_setting_the_value_by_hand():
    with tempfile.TemporaryDirectory() as tmp:
        write_recs(tmp, n=2)
        g, fr, b = loop_graph(tmp)
        fr.workers = 2
        fr.set_sweep(b["bp"].id, "low", [5.0, 20.0])
        swept = run_loop(fr, log=lambda m: None)["outputs"]["table"].df
        col = f"{b['bp'].title}: {next(f.label for f in sweep_fields(b['bp']) if f.name == 'low')}"
        fr.clear_sweep()
        b["bp"].set_params(type(b["bp"].params)(**{**b["bp"].params.__dict__, "low": 20.0}))
        by_hand = run_loop(fr, log=lambda m: None)["outputs"]["table"].df
        at20 = swept[swept[col] == 20.0].drop(columns=[col]).reset_index(drop=True)
        assert len(at20) == len(by_hand) > 0
        num = [c for c in by_hand.columns if pd.api.types.is_numeric_dtype(by_hand[c])]
        assert np.allclose(at20[num].to_numpy(float), by_hand[num].to_numpy(float), equal_nan=True)


def test_save_blocks_write_one_file_per_value():
    with tempfile.TemporaryDirectory() as tmp:
        write_recs(tmp, n=2)
        g, fr, b = loop_graph(tmp, save="{name}_filt.npz")
        own = fr.inner.add_node(M.SinkNode("save", path="{name}_low{value}.npz"))
        fr.inner.connect(b["bp"], "out", own, "in")
        fr.workers = 1
        fr.set_sweep(b["bp"].id, "low", [5.0, 7.5])
        res = run_loop(fr, log=lambda m: None)
        assert [s["status"] for s in res["status"]] == ["done"] * 4
        for i in range(2):
            for v in ("5", "7.5"):
                assert os.path.exists(os.path.join(tmp, f"rec{i}_filt_{v}.npz"))   # "_{value}" was added
                assert os.path.exists(os.path.join(tmp, f"rec{i}_low{v}.npz"))     # {value} where it was put
        assert [os.path.basename(f) for f in fr.resolved_files()] == ["rec0.npz", "rec1.npz"]


def test_sweep_is_saved_changes_the_fingerprint_and_is_undone():
    with tempfile.TemporaryDirectory() as tmp:
        write_recs(tmp, n=1)
        g, fr, gain = _gain_frame(tmp)
        before = Engine(log=lambda m: None).loop_signature(fr)
        fr.set_sweep(gain.id, "k", [2.0, 3.0])
        assert Engine(log=lambda m: None).loop_signature(fr) != before
        again = Graph.from_dict(g.to_dict())
        fr2 = next(n for n in again.nodes.values() if isinstance(n, M.ForEachNode))
        assert fr2.sweep == [{"node": gain.id, "param": "k", "values": [2.0, 3.0]}]
        assert fr2.sweep_column() == "_SweepGain: Gain"
        snap = fr.to_dict()
        fr.clear_sweep()
        assert _update_foreach(fr, snap) and fr.sweep == snap["sweep"]   # undo brings it back


def test_problems_stop_the_run():
    with tempfile.TemporaryDirectory() as tmp:
        write_recs(tmp, n=1)
        g, fr, gain = _gain_frame(tmp)
        fr.set_sweep(gain.id, "k", [])
        assert any("no values" in p for p in check_frame(fr))
        fr.set_sweep(gain.id, "k", [2.0])
        fr.inner.remove_node(gain)
        assert fr.sweep_target() is None and any("no longer in the frame" in p for p in check_frame(fr))


def test_sweep_form_and_auto_removal_in_the_app():
    from helpers.qt import close_window, main_window, pump
    from nims.framework.gui.dialogs.sweep_dialog import SweepDialog, range_values
    assert range_values(100, 400, 100) == [100, 200, 300, 400]
    assert range_values(1.0, 0.0, 0.25) == [1.0, 0.75, 0.5, 0.25, 0.0]
    assert range_values(1, 10, 4, as_int=True) == [1, 5, 9]
    with tempfile.TemporaryDirectory() as tmp:
        write_recs(tmp, n=2)
        w = main_window()
        try:
            fr = F.new_frame(w.ws.graph, pos=(0, 0), pattern=os.path.join(tmp, "*.npz"))
            gain = fr.inner.add_node(M.ProcessorNode("_SweepGain", pos=(220, 120)))
            fr.inner.connect(fr.current_node(), "out", gain, "in")
            dlg = SweepDialog(fr, w)
            assert dlg.node() is gain and dlg.field().name == "k"
            dlg.from_box.setValue(1.0)
            dlg.to_box.setValue(2.0)
            dlg.step_box.setValue(0.5)
            dlg._add(range_values(1.0, 2.0, 0.5))
            dlg._add([1.5, 4.0])                                   # each value once, kept sorted
            assert dlg.values == [1.0, 1.5, 2.0, 4.0] and dlg.ok.isEnabled()
            assert "2 files × 4 = 8 runs" in dlg.summary.text()
            dlg._accept()
            assert dlg.result_value() == ("set", [{"node": gain.id, "param": "k", "values": [1.0, 1.5, 2.0, 4.0]}])
            fr.set_sweep(*dlg.result_value()[1:])
            dlg.close()
            assert fr.sweep_column() == "_SweepGain: Gain"
            fr.inner.remove_node(gain)                             # the swept block leaves: the sweep goes
            assert pump(lambda: fr.sweep is None)
            assert "parameter sweep was removed" in w.log_view.toPlainText()
        finally:
            close_window(w)


def test_a_grid_runs_every_combination_with_its_values():
    """Two swept parameters: runs = files × every combination; each run computed with its two values (known answer:
    mean × k × sign × n), one column per parameter in the tables; Save blocks write one file per combination."""
    with tempfile.TemporaryDirectory() as tmp:
        paths = write_recs(tmp, n=2)
        g, fr, gain = _gain_frame(tmp)
        save = fr.inner.add_node(M.SinkNode("save", path="{name}_k{value1}_n{value2}.npz"))
        both = fr.inner.add_node(M.SinkNode("save", path="{name}_all.npz"))
        fr.inner.connect(gain, "out", save, "in")
        fr.inner.connect(gain, "out", both, "in")
        fr.set_sweep([{"node": gain.id, "param": "k", "values": [2.0, 3.0]},
                      {"node": gain.id, "param": "n", "values": [1, 4, 5]}])
        assert fr.sweep_combos() == [(2.0, 1), (2.0, 4), (2.0, 5), (3.0, 1), (3.0, 4), (3.0, 5)]
        assert fr.runs_text(2) == "2 files × 2 × 3 = 12 runs"
        res = run_loop(fr, log=lambda m: None)
        assert [s["status"] for s in res["status"]] == ["done"] * 12
        df = res["outputs"]["table"].df
        assert list(df.columns[:3]) == ["file", "_SweepGain: Gain", "_SweepGain: Repeats"]
        means = dict(zip(["rec0", "rec1"], _file_means(paths)))
        for _, row in df.iterrows():
            want = means[row["file"]] * row["_SweepGain: Gain"] * row["_SweepGain: Repeats"]
            assert np.isclose(row["mean"], want, rtol=1e-5), row.to_dict()
        status = res["outputs"]["status"].df
        assert list(status.columns[:3]) == ["file", "_SweepGain: Gain", "_SweepGain: Repeats"] and len(status) == 12
        for name in ("rec0", "rec1"):
            for k in ("2", "3"):
                for n in ("1", "4", "5"):
                    assert os.path.exists(os.path.join(tmp, f"{name}_k{k}_n{n}.npz"))
                    assert os.path.exists(os.path.join(tmp, f"{name}_all_{k}_{n}.npz"))   # "_{value}": all values
        # a workspace saved before grids existed: its one sweep reads as one parameter
        old = fr.to_dict()
        old["sweep"] = {"node": gain.id, "param": "k", "values": [2.0]}
        assert M.ForEachNode.from_dict(old).sweep == [{"node": gain.id, "param": "k", "values": [2.0]}]
        # the same parameter twice counts once
        fr.set_sweep([{"node": gain.id, "param": "k", "values": [2.0]}, {"node": gain.id, "param": "k", "values": [3.0]}])
        assert fr.sweep == [{"node": gain.id, "param": "k", "values": [2.0]}]


def test_a_sweep_without_files_runs_the_combinations_alone():
    """No recordings: a Signal generator inside makes the data; the runs are the combinations (run1, run2 …), the
    tables start with "run"; a Current file block that feeds blocks, a missing sweep or a Save block next to the
    recordings is refused with a reason."""
    with tempfile.TemporaryDirectory() as tmp:
        g = M.Graph()
        fr = F.new_frame(g, pos=(0, 0), pattern="")
        fr.set_source(mode=M.ForEachNode.NONE)
        gen = fr.inner.add_node(M.ProcessorNode("Signal generator", pos=(220, 120)))
        gain = fr.inner.add_node(M.ProcessorNode("_SweepGain", pos=(330, 120)))
        mean = fr.inner.add_node(M.ProcessorNode("_MeanTable", pos=(440, 120)))
        fr.inner.connect(gen, "out", gain, "in")
        fr.inner.connect(gain, "out", mean, "in")
        fr.inner.connect(mean, "out", fr.output_nodes()[0], "in")
        fr.workers = 1
        assert any("sweep" in p for p in check_frame(fr))
        fr.set_sweep([{"node": gain.id, "param": "k", "values": [1.0, 2.0]},
                      {"node": gain.id, "param": "sign", "values": ["+", "-"]}])
        assert fr.runs_text() == "2 × 2 = 4 runs" and not check_frame(fr)
        save = fr.inner.add_node(M.SinkNode("save", path="{name}.npz"))
        fr.inner.connect(gain, "out", save, "in")
        assert any("choose a folder" in p for p in check_frame(fr))
        save.path = os.path.join(tmp, "{name}_{value}.npz")
        res = run_loop(fr, log=lambda m: None)
        assert [s["status"] for s in res["status"]] == ["done"] * 4
        df = res["outputs"]["table"].df
        assert list(df["run"]) == ["run1", "run2", "run3", "run4"] and list(df.columns[:3]) == \
            ["run", "_SweepGain: Gain", "_SweepGain: Sign"]
        base = float(df["mean"].iloc[0])                     # k 1, +
        assert np.allclose(df["mean"], [base, -base, 2 * base, -2 * base], rtol=1e-5)
        assert sorted(os.listdir(tmp)) == ["run1_1_+.npz", "run2_1_-.npz", "run3_2_+.npz", "run4_2_-.npz"]
        fr.inner.connect(fr.current_node(), "out", gain, "in")   # nothing to load: said before the run
        assert any("Current file" in p for p in check_frame(fr))


def test_the_sweep_form_builds_a_grid():
    from helpers.qt import close_window, main_window
    from nims.framework.gui.dialogs.sweep_dialog import LARGE_RUNS, SweepDialog
    with tempfile.TemporaryDirectory() as tmp:
        write_recs(tmp, n=2)
        w = main_window()
        try:
            fr = F.new_frame(w.ws.graph, pos=(0, 0), pattern=os.path.join(tmp, "*.npz"))
            gain = fr.inner.add_node(M.ProcessorNode("_SweepGain", pos=(220, 120)))
            fr.inner.connect(fr.current_node(), "out", gain, "in")
            dlg = SweepDialog(fr, w)
            dlg._add([1.0, 2.0])
            dlg.add_axis()                                        # the next parameter: Repeats
            assert dlg.field().name == "n" and not dlg.ok.isEnabled()   # no values yet
            dlg._add([1, 2, 3])
            assert dlg.ok.isEnabled() and "2 files × 2 × 3 = 12 runs" in dlg.summary.text()
            dlg.param.setCurrentIndex(0)                          # Gain again: chosen twice
            assert not dlg.ok.isEnabled() and "twice" in dlg.summary.text()
            dlg.param.setCurrentIndex(1)
            dlg._add([1, 2, 3])
            dlg.axis_list.setCurrentRow(0)
            assert dlg.field().name == "k" and dlg.values == [1.0, 2.0]
            dlg._add([float(v) for v in range(3, 3 + LARGE_RUNS)])  # many runs: said
            assert "many runs" in dlg.summary.text()
            dlg.remove_axis(0)
            assert len(dlg.axes) == 1 and dlg.field().name == "n"
            dlg._accept()
            assert dlg.result_value() == ("set", [{"node": gain.id, "param": "n", "values": [1, 2, 3]}])
            dlg.close()
        finally:
            close_window(w)


def test_grid_edges_names_saves_and_memory():
    """Two blocks of one title swept: their own columns; a name with only {value1} still gets every value (no run
    writes over another, and colliding names are refused before the run); a Save block run on its own inside a
    swept frame or a frame without files works; the memory estimate takes the most demanding swept value."""
    from nims.framework.graph.foreach_run import job_memory
    with tempfile.TemporaryDirectory() as tmp:
        write_recs(tmp, n=1)
        g, fr, gain = _gain_frame(tmp)
        gain2 = fr.inner.add_node(M.ProcessorNode("_SweepGain", pos=(300, 200)))
        mean = next(n for n in fr.inner.nodes.values() if getattr(n, "processor", "") == "_MeanTable")
        fr.inner.disconnect(fr.inner.input_link(mean, "in"))
        fr.inner.connect(gain, "out", gain2, "in")
        fr.inner.connect(gain2, "out", mean, "in")
        fr.set_sweep([{"node": gain.id, "param": "k", "values": [1.0, 2.0]},
                      {"node": gain2.id, "param": "k", "values": [10.0, 20.0]}])
        assert fr.sweep_columns() == ["_SweepGain: Gain", "_SweepGain (2): Gain"]
        save = fr.inner.add_node(M.SinkNode("save", path="{name}_{value1}.npz"))
        fr.inner.connect(gain2, "out", save, "in")
        res = run_loop(fr, log=lambda m: None)
        df = res["outputs"]["table"].df
        assert sorted(zip(df["_SweepGain: Gain"], df["_SweepGain (2): Gain"])) == \
            [(1.0, 10.0), (1.0, 20.0), (2.0, 10.0), (2.0, 20.0)]
        saved = sorted(f for f in os.listdir(tmp) if f.startswith("rec0_"))
        assert len(saved) == 4, saved                           # one file per combination
        save.path = os.path.join(tmp, "same.npz")
        assert any("same file" in p or "again for every" in p for p in check_frame(fr))
        write_recs(tmp, n=2)                                  # two recordings, a name without them: collides
        save.path = os.path.join(tmp, "{value}.npz")
        assert any("same file" in p for p in check_frame(fr))
        write_recs(tmp, n=1)
        for f in ("rec1.npz",):
            os.remove(os.path.join(tmp, f))
        # the Save block run by itself (Run on the block): the blocks' own values fill {value}
        save.path = "{name}_{value1}_{value2}.npz"
        assert Engine(log=lambda m: None).run(g, targets=[save]) == []
        assert os.path.exists(os.path.join(tmp, "rec0_1_1.npz"))
        # no files: the same, with a folder of its own
        fr.set_source(mode=M.ForEachNode.NONE)
        fr.inner.remove_node(fr.current_node())
        gen = fr.inner.add_node(M.ProcessorNode("Signal generator", pos=(100, 120)))
        fr.inner.connect(gen, "out", gain, "in")
        save.path = os.path.join(tmp, "gen_{value}.npz")
        assert Engine(log=lambda m: None).run(g, targets=[save]) == []
        assert os.path.exists(os.path.join(tmp, "gen_1_1.npz"))
    with tempfile.TemporaryDirectory() as tmp:           # memory: the most demanding swept value counts
        write_recs(tmp, n=1, n_samp=20_000)
        g, fr, _b = loop_graph(tmp)
        gr = fr.inner.add_node(M.ProcessorNode("Granger causality", {"max_order": 5}))
        fr.inner.connect(fr.current_node(), "out", gr, "in")
        small = job_memory(fr)
        fr.set_sweep(gr.id, "max_order", [5, 50])
        assert job_memory(fr) > 3 * small and gr.params.max_order == 5   # the block keeps its own value


def test_a_copied_pasted_or_template_frame_keeps_its_sweep():
    """Copying a frame, pasting it (clipboard dict) or loading it from a template gives its blocks new ids; the
    sweep follows them, so the copy runs the same combinations."""
    from nims.framework.graph.template import group_from_template, template_dict
    g = M.Graph()
    fr = F.new_frame(g, pos=(0, 0), pattern="")
    fr.set_source(mode=M.ForEachNode.NONE)
    gen = fr.inner.add_node(M.ProcessorNode("Signal generator", {"n_channels": 1, "duration": 0.1, "fs": 1000.0}))
    mean = fr.inner.add_node(M.ProcessorNode("_MeanTable"))
    fr.inner.connect(gen, "out", mean, "in")
    fr.inner.connect(mean, "out", fr.output_nodes()[0], "in")
    fr.workers = 1
    fr.set_sweep(gen.id, "seed", [1, 2])
    want = run_loop(fr, log=lambda m: None)["outputs"]["table"].df["mean"].tolist()
    pasted = M.node_from_dict(F.reid_container(dict(fr.to_dict(), id=M.new_id())))
    for copy_ in (F.copy_frame(fr), pasted, group_from_template(template_dict(fr))):
        g.add_node(copy_)
        assert copy_.sweep[0]["node"] in copy_.inner.nodes and copy_.sweep[0]["node"] != gen.id
        assert not check_frame(copy_)
        copy_.workers = 1
        assert run_loop(copy_, log=lambda m: None)["outputs"]["table"].df["mean"].tolist() == want


def test_a_copied_frame_keeps_a_sweep_of_a_block_inside_a_group():
    """The sweep may name a block inside a group of the frame: copies give that block a new id too, and the sweep
    follows it."""
    from nims.framework.graph.template import group_from_template, template_dict
    g = M.Graph()
    fr = F.new_frame(g, pos=(0, 0), pattern="")
    fr.set_source(mode=M.ForEachNode.NONE)
    gen = fr.inner.add_node(M.ProcessorNode("Signal generator", {"n_channels": 1, "duration": 0.1, "fs": 1000.0}))
    grp = fr.inner.add_node(M.GroupNode(title="G"))
    gi = grp.inner.add_node(M.GroupInputNode("in"))
    flt = grp.inner.add_node(M.ProcessorNode("Frequency filter", {"low": 10.0, "high": 200.0}))
    go = grp.inner.add_node(M.GroupOutputNode("out"))
    grp.inner.connect(gi, "out", flt, "in")
    grp.inner.connect(flt, "out", go, "in")
    fr.inner.connect(gen, "out", grp, "in")
    fr.set_sweep(flt.id, "low", [5.0, 20.0])
    pasted = M.node_from_dict(F.reid_container(dict(fr.to_dict(), id=M.new_id())))
    for copy_ in (F.copy_frame(fr), pasted, group_from_template(template_dict(fr))):
        target = copy_.sweep_targets()[0]
        assert target is not None and target[0].processor == "Frequency filter" and target[0].id != flt.id
        assert not check_frame(copy_)
