"""Minimise / expand buttons on canvas blocks (offscreen Qt)."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPointF, Qt  # noqa: E402
from PySide6.QtGui import QTransform  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from nims.framework.core import load_plugins  # noqa: E402
from nims.framework.graph import model as M  # noqa: E402

load_plugins()


def _scene_with(*nodes):
    from nims.framework.gui.canvas.scene import GraphScene
    app = QApplication.instance() or QApplication([])
    g = M.Graph()
    for n in nodes:
        g.add_node(n)
    sc = GraphScene()
    sc.set_graph(g)
    return app, g, sc


def test_view_modes_resize_blocks_and_persist():
    proc = M.ProcessorNode("Artifact rejection", {"auto": True})  # many parameters
    sink = M.SinkNode("ram")
    data = M.DataNode()
    data.cached_summary = {"type": "Continuous", "channels": 4, "fs": "1000 Hz"}
    app, g, sc = _scene_with(proc, sink, data)
    for node in (proc, sink, data):
        item = sc.node_items[node.id]
        normal = item.boundingRect().height()
        item.set_view_mode("min")
        small = item.boundingRect().height()
        item.set_view_mode("max")
        big = item.boundingRect().height()
        assert small < normal <= big, (node.title, small, normal, big)
        item.toggle_view("max")  # clicking the active button returns to normal
        assert node.view_mode == "normal"
    item = sc.node_items[proc.id]
    item.set_view_mode("max")
    assert item.param_panel.expanded and all(e.isVisibleTo(item.param_panel) for e in item.param_panel.editors.values())
    item.set_view_mode("normal")
    assert not item.param_panel.expanded
    item.set_view_mode("min")
    d = proc.to_dict()
    assert d["view"] == "min"
    again = M.node_from_dict(d)
    assert again.view_mode == "min"
    assert "view" not in sink.to_dict()  # normal is the default and not stored


def test_clicking_control_button_toggles_without_moving():
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QGraphicsSceneMouseEvent
    proc = M.ProcessorNode("Frequency filter", pos=(100, 100))
    app, g, sc = _scene_with(proc)
    item = sc.node_items[proc.id]
    r = item.control_rects()["min"]
    for which, rect in item.control_rects().items():   # a click there reaches the block (not the empty canvas)
        assert sc.itemAt(item.mapToScene(rect.center()), QTransform()) is item, which
    ev = QGraphicsSceneMouseEvent(QEvent.GraphicsSceneMousePress)
    ev.setPos(r.center())
    ev.setScenePos(item.mapToScene(r.center()))
    ev.setButton(Qt.LeftButton)
    ev.setButtons(Qt.LeftButton)
    item.mousePressEvent(ev)
    assert proc.view_mode == "min" and ev.isAccepted()
    assert item.pos() == QPointF(100, 100)


def test_channel_spacing_steps():
    from nims.modlib.internal.widgets.spacing_spin import SpacingSpinBox, next_spacing
    up = [50.0]
    while up[-1] < 6000:
        up.append(next_spacing(up[-1], True))
    assert up[:6] == [50, 60, 70, 80, 90, 100]
    assert [v for v in up if 100 <= v <= 500] == [100, 150, 200, 250, 300, 350, 400, 450, 500]
    assert [v for v in up if 500 <= v <= 1000] == [500, 600, 700, 800, 900, 1000]
    assert [v for v in up if 1000 <= v <= 5000] == [1000 + 500 * i for i in range(9)]
    assert up[-1] == 6000  # 1000 steps above 5000
    # down from a boundary uses the finer step; off-grid values snap to the grid
    assert [next_spacing(v, False) for v in (100, 500, 1000, 5000)] == [90, 450, 900, 4500]
    assert next_spacing(137, True) == 150 and next_spacing(137, False) == 100
    assert next_spacing(10, False) == 10  # minimum
    app = QApplication.instance() or QApplication([])
    box = SpacingSpinBox()
    box.setValue(480)
    box.stepBy(1)
    assert box.value() == 500
    box.stepBy(1)
    assert box.value() == 600
    box.stepBy(-2)
    assert box.value() == 450
