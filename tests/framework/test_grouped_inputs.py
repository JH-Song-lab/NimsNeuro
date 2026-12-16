"""Grouped inputs (core/registry.py "in**"): the input side is split into group sections, each growing like a
variadic input, a new empty section after the last used one; port names stay as they are when other links go;
the block receives {group: {port: value}}; names come from the block (default A, B, C, …)."""
import os
import tempfile
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QPointF

from helpers.qt import close_window, main_window, pump
from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS, group_letter, processor
from nims.framework.datatype import SignalData, TableData
from nims.framework.graph import model as M
from nims.framework.graph.engine import Engine
from nims.framework.graph.serialize import Workspace

load_plugins()

SEEN = {}


@dataclass
class _GP:
    names: str = ""      # "ctrl,drug": the block's names of its sections


@processor("GI groups", inputs={"in**": SignalData}, outputs={"out": TableData}, params=_GP, category="test",
           groups=(2, 3), group_names=lambda p: dict(enumerate([s for s in p.names.split(",")], 1)))
def _groups(p, **inputs):
    SEEN["in"] = {g: dict(ports) for g, ports in inputs["in"].items()}
    import pandas as pd
    rows = [{"group": g, "port": port, "mean": float(np.mean(v.data))}
            for g, ports in inputs["in"].items() for port, v in ports.items()]
    return TableData(pd.DataFrame(rows))


@processor("GI two", inputs={"in**": SignalData, "ref?": SignalData}, outputs={"out": SignalData}, category="test",
           groups=(2, 2))
def _two(p, **inputs):
    return next(iter(next(iter(inputs["in"].values())).values()))


@dataclass
class _CP:
    value: float = 0.0


@processor("GI const", inputs={}, outputs={"out": SignalData}, params=_CP, category="test")
def _const(p, **inputs):
    return SignalData(data=np.full((1, 50), p.value, np.float32), fs=1000.0, channels=[1])


def _source(g, value):
    return g.add_node(M.ProcessorNode("GI const", {"value": float(value)}))


def test_letters():
    assert [group_letter(k) for k in (1, 2, 26, 27, 28)] == ["A", "B", "Z", "AA", "AB"]


def test_sections_grow_and_ports_keep_their_names():
    g = M.Graph()
    node = g.add_node(M.ProcessorNode("GI groups"))
    assert list(node.inputs()) == ["in1.1", "in2.1"]                    # two sections shown, one free port each
    a1, a2, b1 = (_source(g, v) for v in (1, 2, 10))
    g.connect(a1, "out", node, "in1.1")
    assert list(node.inputs()) == ["in1.1", "in1.2", "in2.1"]
    g.connect(a2, "out", node, "in1.2")
    g.connect(b1, "out", node, "in2.1")
    assert list(node.inputs()) == ["in1.1", "in1.2", "in1.3", "in2.1", "in2.2", "in3.1"]   # a third section
    c1 = _source(g, 20)
    g.connect(c1, "out", node, "in3.1")
    assert "in4.1" not in node.inputs()                                 # at most 3 sections
    g.disconnect(g.input_link(node, "in1.1"))                           # the others keep their names
    assert node.grouped_ports("in") == {1: ["in1.2"], 2: ["in2.1"], 3: ["in3.1"]}
    assert "in1.1" in node.inputs() and "in1.2" in node.inputs()
    assert node.group_names() == {1: "A", 2: "B", 3: "C"}
    node.set_params(PROCESSORS["GI groups"].params_cls(names="ctrl,drug"))
    assert node.group_names() == {1: "ctrl", 2: "drug", 3: "C"}


def test_the_block_gets_its_inputs_by_group_and_port():
    g = M.Graph()
    node = g.add_node(M.ProcessorNode("GI groups"))
    for port, v in (("in1.1", 1), ("in1.2", 3), ("in2.1", 10)):
        g.connect(_source(g, v), "out", node, port)
    out = Engine(log=lambda m: None, commit=False).evaluate(g, node, inputs=False)["outputs"]["out"]
    assert list(SEEN["in"]) == [1, 2] and list(SEEN["in"][1]) == ["in1.1", "in1.2"] and list(SEEN["in"][2]) == ["in2.1"]
    assert np.allclose(out.df["mean"], [1, 3, 10], atol=0.5)


def test_two_fixed_sections_and_a_fixed_port_together():
    g = M.Graph()
    node = g.add_node(M.ProcessorNode("GI two"))
    assert list(node.inputs()) == ["ref", "in1.1", "in2.1"]
    g.connect(_source(g, 1), "out", node, "in2.1")
    assert list(node.inputs()) == ["ref", "in1.1", "in2.1", "in2.2"]   # never a third section


def test_saved_and_opened_again():
    g = M.Graph()
    node = g.add_node(M.ProcessorNode("GI groups", {"names": "ctrl,drug"}))
    g.connect(_source(g, 0), "out", node, "in1.1")
    g.connect(_source(g, 1), "out", node, "in1.2")
    g.disconnect(g.input_link(node, "in1.1"))
    g.connect(_source(g, 2), "out", node, "in2.1")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "w.nimsws")
        Workspace(g, path).save()
        back = Workspace.load(path).graph
    n2 = next(n for n in back.nodes.values() if n.title == "GI groups")
    assert n2.grouped_ports("in") == {1: ["in1.2"], 2: ["in2.1"]} and n2.group_names()[2] == "drug"
    assert not back.all_dropped_links()


def test_the_run_check_sizes_grouped_inputs():
    from nims.framework.graph.run_check import Est, block_estimate
    node = M.ProcessorNode("GI groups")
    need, _ = block_estimate(node, [("in1.1", Est(4000)), ("in2.1", Est(4000))])
    assert need >= 0


def test_the_block_draws_group_names_and_sections():
    w = main_window()
    try:
        node = w.add_processor("GI groups", QPointF(300, 0))
        for i, port in enumerate(("in1.1", "in2.1")):
            src = w.add_processor("GI const", QPointF(0, 120 * i))
            w.graph.connect(src, "out", node, port)
        pump(timeout=0.3)
        item = w.scene.node_items[node.id]
        item.refresh()
        assert item.port_label("in2.1") == "B 1" and len(item._dividers) == 2
        ys = [item.in_ports[p].pos().y() for p in node.inputs()]
        assert ys == sorted(ys)                                          # top to bottom in section order
    finally:
        close_window(w)


def test_links_go_to_ports_not_drawn_yet_and_copies_keep_them():
    # copies, ungrouping and undo put links back in any order and with gaps: in1.2 without in1.1, in3.1 with
    # section 2 empty; a block with groups=(2, 3) still has no fourth section
    g = M.Graph()
    node = g.add_node(M.ProcessorNode("GI groups"))
    g.connect(_source(g, 1), "out", node, "in1.2")
    g.connect(_source(g, 2), "out", node, "in3.1")
    assert node.grouped_ports("in") == {1: ["in1.2"], 3: ["in3.1"]}
    assert g.can_connect(_source(g, 3), "out", node, "in4.1") is not None
    w = main_window()
    try:
        srcs = [w.add_processor("GI const", QPointF(0, 100 * i)) for i in range(3)]
        block = w.add_processor("GI groups", QPointF(300, 0))
        first = w.graph.connect(srcs[0], "out", block, "in1.1")
        w.graph.connect(srcs[1], "out", block, "in1.2")
        w.graph.connect(srcs[2], "out", block, "in2.1")
        w.graph.disconnect(first)                                       # a gap: in1.2 without in1.1
        w.scene.clearSelection()
        for n in (srcs[1], srcs[2], block):
            w.scene.node_items[n.id].setSelected(True)
        w.duplicate_selected()
        copy = next(n for n in w.graph.nodes.values() if getattr(n, "processor", "") == "GI groups" and n is not block)
        assert sorted(l.dst_port for l in w.graph.links.values() if l.dst == copy.id) == ["in1.2", "in2.1"]
        drawn = sorted(li.link.dst_port for li in w.scene.link_items.values() if li.link.dst == copy.id)
        assert drawn == ["in1.2", "in2.1"]                              # and both wires are drawn
    finally:
        close_window(w)


def test_ungrouping_draws_a_wire_to_a_port_after_a_gap():
    from nims.framework.graph import grouping
    w = main_window()
    try:
        srcs = [w.add_processor("GI const", QPointF(0, 100 * i)) for i in range(3)]
        block = w.add_processor("GI groups", QPointF(300, 0))
        first = w.graph.connect(srcs[0], "out", block, "in1.1")
        w.graph.connect(srcs[1], "out", block, "in1.2")
        w.graph.connect(srcs[2], "out", block, "in2.1")
        w.graph.disconnect(first)
        grp = grouping.group_nodes(w.graph, {srcs[1].id, srcs[2].id, block.id})
        pump(timeout=0.1)
        grouping.ungroup(w.graph, grp)
        pump(timeout=0.1)
        drawn = sorted(li.link.dst_port for li in w.scene.link_items.values() if li.link.dst == block.id)
        assert drawn == ["in1.2", "in2.1"]
    finally:
        close_window(w)
