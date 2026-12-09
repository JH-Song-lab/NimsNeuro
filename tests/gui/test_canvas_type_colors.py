"""Links and ports coloured by data type; a double-clicked link says what flows through it (offscreen Qt)."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from dataclasses import dataclass  # noqa: E402

from PySide6.QtCore import QPoint  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from nims.framework.core import load_plugins  # noqa: E402
from nims.framework.datatype import (ClusterData, DataObject, EpochedData, EventData, SignalData, SpikeData,  # noqa: E402
                       SpectrumData, TableData)
from nims.framework.graph import model as M  # noqa: E402
from nims.framework.graph.engine import Engine  # noqa: E402

from helpers.spike import spiky_signal  # noqa: E402

load_plugins()


def _scene(g):
    from nims.framework.gui.canvas.scene import GraphScene
    app = QApplication.instance() or QApplication([])
    sc = GraphScene()
    sc.set_graph(g)
    return app, sc


def _link(sc, src, dst):
    return next(li for li in sc.link_items.values() if li.link.src == src.id and li.link.dst == dst.id)


def test_each_data_type_has_its_own_colour_and_plain_name():
    from nims.framework.gui.canvas.items.type_colors import ANY, type_color, type_name, type_text
    main = [SignalData, EpochedData, EventData, SpikeData, ClusterData, TableData, SpectrumData]
    names = {type_color(t).name() for t in main}
    assert len(names) == len(main)                                    # all different
    assert type_color(DataObject).name() == ANY.name() and type_name(DataObject) == "Any data"
    assert type_name(SignalData) == "Continuous" and "Continuous signal" in type_text(SignalData)

    @dataclass
    class MyClusters(ClusterData):                                     # a plugin's variant: its parent's colour
        pass

    @dataclass
    class MyThing(DataObject):                                         # a plugin type of its own: steady colour
        pass

    assert type_color(MyClusters).name() == type_color(ClusterData).name()
    assert "Clusters" in type_text(MyClusters)
    assert type_color(MyThing).name() != ANY.name() and type_color(MyThing).name() == type_color(MyThing).name()


def test_links_ports_follow_the_type_and_learn_it_once_the_block_ran():
    from nims.framework.gui.canvas.items.type_colors import ANY, type_color
    g = M.Graph()
    d = g.add_node(M.DataNode())
    d.data = spiky_signal(n_ch=2, seconds=0.5)
    py = g.add_node(M.ProcessorNode("Python"))                         # output declared as "any data"
    flt = g.add_node(M.ProcessorNode("Frequency filter"))
    det = g.add_node(M.ProcessorNode("Spike Detection", {"method": "µV", "mode": "Both", "high": 40.0, "low": -40.0}))
    fr = g.add_node(M.ProcessorNode("Firing Rate"))
    g.connect(d, "out", py, "in1")
    g.connect(py, "out", flt, "in")
    g.connect(flt, "out", det, "in")
    g.connect(det, "spikes", fr, "spikes")
    app, sc = _scene(g)
    blue = type_color(SignalData).name()
    assert _link(sc, d, py).flow_type() is SignalData
    out = sc.node_items[py.id].port("out", True)
    assert out.flow_type() is DataObject and type_color(_link(sc, py, flt).flow_type()).name() == ANY.name()
    assert sc.node_items[fr.id].port("spikes", False).flow_type() is SpikeData
    Engine(log=lambda *a: None).evaluate(g, py)                        # the block ran: it gave a signal
    assert py.out_types == {"out": SignalData}
    sc.on_graph_event("node_state", {"node": py, "graph": g})
    assert out.flow_type() is SignalData and type_color(_link(sc, py, flt).flow_type()).name() == blue
    assert sc.node_items[flt.id].port("in", False).flow_type() is SignalData
    assert "out_types" not in str(py.to_dict())                        # not saved with the workspace


def test_double_clicked_link_tells_what_flows_through_it():
    from nims.framework.gui.canvas.items.link_info import LinkInfo, show_link_info
    g = M.Graph()
    d = g.add_node(M.DataNode())
    d.data = spiky_signal(n_ch=2, seconds=0.5)
    det = g.add_node(M.ProcessorNode("Spike Detection", {"method": "µV", "mode": "Both", "high": 40.0, "low": -40.0}))
    clu = g.add_node(M.ProcessorNode("Spike Clustering"))
    fr = g.add_node(M.ProcessorNode("Firing Rate"))
    g.connect(d, "out", det, "in")
    g.connect(det, "spikes", clu, "spikes")
    g.connect(clu, "clusters", fr, "spikes")
    app, sc = _scene(g)
    li = _link(sc, clu, fr)

    class _Click:
        def screenPos(self):
            return QPoint(100, 100)

        def accept(self):
            pass

    li.mouseDoubleClickEvent(_Click())                                 # what a double click does
    popup = sc._link_info
    assert isinstance(popup, LinkInfo) and popup.isVisible()
    text = popup.label.text()
    assert "Clusters" in text and "Spike Clustering · clusters" in text and "Firing Rate · spikes" in text
    assert "spikes sorted into units" in text and "the input accepts Spikes" in text
    popup.close()
    info = show_link_info(_link(sc, d, det), QPoint(0, 0))
    assert "Continuous" in info.label.text() and "accepts" not in info.label.text()
    info.close()


def test_a_link_the_input_cannot_take_is_red_and_dashed():
    """Spikes may be drawn into a Clusters input (a more general type); once the block above has run, the link
    shows that it cannot work and says what to connect instead. A fitting link stays as it was."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage, QPainter
    from nims.framework.gui.canvas.items.link import MISMATCH
    g = M.Graph()
    d = g.add_node(M.DataNode())
    d.data = spiky_signal(n_ch=2, seconds=0.5)
    det = g.add_node(M.ProcessorNode("Spike Detection", {"method": "µV", "mode": "Both", "high": 40.0, "low": -40.0}))
    cur = g.add_node(M.ProcessorNode("Spike Curation"))
    fr = g.add_node(M.ProcessorNode("Firing Rate"))
    g.connect(d, "out", det, "in")
    g.connect(det, "spikes", cur, "clusters")
    g.connect(det, "spikes", fr, "spikes")
    app, sc = _scene(g)
    wrong, right = _link(sc, det, cur), _link(sc, det, fr)
    assert wrong.mismatch() is None                                   # not run yet: nothing known
    seen = []                    # the canvas gets an event once the types are known (its "done" event went out before)
    g.listeners.append(lambda ev, **kw: ev == "node_types" and kw["node"] is det and seen.append(wrong.mismatch()))
    Engine(log=lambda *a: None).evaluate(g, det)
    assert seen and "Clusters" in seen[0]
    sc.on_graph_event("node_types", {"node": det, "graph": g})
    assert "Clusters" in wrong.mismatch() and right.mismatch() is None
    det.params.high = 41.0                                            # changed: the types are not known any more
    det.changed()
    assert wrong.mismatch() is None and det.out_types is None
    Engine(log=lambda *a: None).evaluate(g, det)

    pens = []

    class _Rec(QPainter):
        def setPen(self, pen, *a):
            if hasattr(pen, "style"):
                pens.append((pen.color().name(), pen.style()))
            super().setPen(pen, *a)
    img = QImage(400, 300, QImage.Format_ARGB32)
    p = _Rec(img)
    wrong.paint(p)
    p.end()
    assert (MISMATCH.name(), Qt.DashLine) in pens


def test_a_ram_block_forgets_the_type_it_held_when_cleared_or_changed():
    """A RAM block between: cleared (or changed upstream), it no longer colours its links by the old result."""
    g = M.Graph()
    d = g.add_node(M.DataNode())
    d.data = spiky_signal(n_ch=2, seconds=0.5)
    det = g.add_node(M.ProcessorNode("Spike Detection", {"method": "µV", "mode": "Both", "high": 40.0, "low": -40.0}))
    ram = g.add_node(M.SinkNode("ram"))
    cur = g.add_node(M.ProcessorNode("Spike Curation"))
    g.connect(d, "out", det, "in")
    g.connect(det, "spikes", ram, "in")
    g.connect(ram, "out", cur, "clusters")
    app, sc = _scene(g)
    Engine(log=lambda *a: None).run(g)
    sc.on_graph_event("node_types", {"node": ram, "graph": g})
    li = _link(sc, ram, cur)
    assert "Clusters" in li.mismatch()
    ram.clear()
    assert ram.out_types is None and li.mismatch() is None
    Engine(log=lambda *a: None).run(g)
    assert li.mismatch() is not None
    det.params.high = 41.0
    det.changed()
    assert ram.out_types is None and li.mismatch() is None
