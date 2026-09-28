"""Scene that mirrors one Graph (the workspace root or a group's inner graph).

Blocks carry inline parameter editors (QGraphicsProxyWidget children): while one of them has
keyboard focus, keys go to the editor (Delete/Backspace do not delete blocks), and clicking
elsewhere on the canvas ends the edit (commits it).
"""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPen
from PySide6.QtWidgets import QGraphicsProxyWidget, QGraphicsScene

from nims.graph import model as M

from .items import DragLinkItem, LinkItem, NodeItem, PortItem, make_item

GRID = 20


class GraphScene(QGraphicsScene):
    nodeDoubleClicked = Signal(object)                    # Node
    contextMenuRequested = Signal(object, object, object)  # item (NodeItem|LinkItem|None), scenePos, screenPos
    linkDroppedOnEmpty = Signal(object, str, bool, object)  # node, port, is_output, scenePos
    filesDropped = Signal(list, object)                   # paths, scenePos
    deleteRequested = Signal()
    message = Signal(str)
    moved = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.graph: M.Graph | None = None
        self.node_items: dict[str, NodeItem] = {}
        self.link_items: dict[str, LinkItem] = {}
        self.busy = False
        self.show_params = True   # inline parameter editors on processor / viewer blocks
        self._drag: DragLinkItem | None = None
        self._moving = False
        self.setSceneRect(QRectF(-5000, -5000, 10000, 10000))

    # graph <-> items ----------------------------------------------------------
    def set_graph(self, graph: M.Graph):
        self.end_editing()  # commit a pending inline edit before its block item goes away
        self.clear()
        self.node_items.clear()
        self.link_items.clear()
        self._drag = None
        self.graph = graph
        for n in graph.nodes.values():
            self._add_node_item(n)
        for l in graph.links.values():
            self._add_link_item(l)

    def _add_node_item(self, node: M.Node):
        item = make_item(node)
        self.addItem(item)
        self.node_items[node.id] = item
        item.refresh()  # layout may depend on scene settings (show_params)
        return item

    def set_show_params(self, on: bool):
        """Show / hide the inline parameter editors on every block."""
        self.show_params = bool(on)
        if not on:
            self.end_editing()
        for item in self.node_items.values():
            item.refresh()

    def end_editing(self):
        """Commit and leave an inline editor that has keyboard focus."""
        focus = self.focusItem()
        if isinstance(focus, QGraphicsProxyWidget):
            panel = focus.widget()
            if hasattr(panel, "commit"):
                panel.commit()  # do not wait for the debounce
            w = panel.focusWidget() if panel is not None else None
            if w is not None:
                w.clearFocus()
            self.setFocusItem(None)

    def _add_link_item(self, link: M.Link):
        s, d = self.node_items.get(link.src), self.node_items.get(link.dst)
        if not s or not d:
            return
        sp, dp = s.port(link.src_port, True), d.port(link.dst_port, False)
        if not sp or not dp:
            return
        item = LinkItem(link, sp, dp)
        self.addItem(item)
        self.link_items[link.id] = item
        sp.update()
        dp.update()

    def _remove_link_item(self, link_id: str):
        item = self.link_items.pop(link_id, None)
        if item:
            item.detach()
            self.removeItem(item)

    def on_graph_event(self, event: str, kw: dict):
        """Apply a model event (delivered on the GUI thread)."""
        g = kw.get("graph")
        if self.graph is None:
            return
        if g is not self.graph:
            # an event inside a group shown in this scene: refresh the group block
            parent = getattr(g, "parent", None)
            while parent is not None and parent.graph is not self.graph:
                parent = parent.graph.parent if parent.graph else None
            if parent is not None and parent.id in self.node_items:
                self.node_items[parent.id].refresh()
            return
        if event == "node_added":
            n = kw["node"]
            if n.id not in self.node_items:
                self._add_node_item(n)
        elif event == "node_removed":
            item = self.node_items.pop(kw["node"].id, None)
            if item:
                for port in list(item.in_ports.values()) + list(item.out_ports.values()):
                    for li in list(port.links):
                        self._remove_link_item(li.link.id)
                self.removeItem(item)
        elif event == "link_added":
            if kw["link"].id not in self.link_items:
                self._add_link_item(kw["link"])
            self._refresh_ids([kw["link"].src, kw["link"].dst])
        elif event == "link_removed":
            self._remove_link_item(kw["link"].id)
            self._refresh_ids([kw["link"].src, kw["link"].dst])
        elif event in ("node_state", "node_changed"):
            self._refresh_ids([kw["node"].id])
        elif event == "invalidated":
            self._refresh_ids(kw["nodes"])

    def _refresh_ids(self, ids):
        for i in ids:
            item = self.node_items.get(i)
            if item:
                item.refresh()
                # ports may have changed (e.g. sink output type); re-attach links
        self._reattach_links()

    def _reattach_links(self):
        for lid, li in list(self.link_items.items()):
            s, d = self.node_items.get(li.link.src), self.node_items.get(li.link.dst)
            sp = s.port(li.link.src_port, True) if s else None
            dp = d.port(li.link.dst_port, False) if d else None
            if sp is not li.src or dp is not li.dst:
                self._remove_link_item(lid)
                if sp and dp:
                    self._add_link_item(li.link)

    def selected_nodes(self) -> list[M.Node]:
        return [i.node for i in self.selectedItems() if isinstance(i, NodeItem)]

    def selected_links(self) -> list[M.Link]:
        return [i.link for i in self.selectedItems() if isinstance(i, LinkItem)]

    # background ------------------------------------------------------------
    def drawBackground(self, p, rect):
        p.fillRect(rect, QColor("#fbfcfd"))
        p.setPen(QPen(QColor("#dfe4e8"), 1.2))
        left, top = math.floor(rect.left() / GRID) * GRID, math.floor(rect.top() / GRID) * GRID
        pts = []
        y = top
        while y < rect.bottom():
            x = left
            while x < rect.right():
                pts.append(QPointF(x, y))
                x += GRID
            y += GRID
        if len(pts) < 40000:
            p.drawPoints(pts)

    # link dragging -------------------------------------------------------------
    def _port_at(self, pos: QPointF) -> PortItem | None:
        for it in self.items(pos):
            if isinstance(it, PortItem):
                return it
        return None

    def _node_at(self, pos: QPointF) -> NodeItem | None:
        for it in self.items(pos):
            if isinstance(it, NodeItem):
                return it
        return None

    def _proxy_at(self, pos: QPointF) -> QGraphicsProxyWidget | None:
        for it in self.items(pos):
            if isinstance(it, QGraphicsProxyWidget):
                return it
        return None

    def mousePressEvent(self, e):
        focus = self.focusItem()
        if isinstance(focus, QGraphicsProxyWidget) and self._proxy_at(e.scenePos()) is not focus:
            self.end_editing()  # clicking elsewhere finishes the inline edit
        if e.button() == Qt.LeftButton and not self.busy:
            port = self._port_at(e.scenePos())
            if port is not None:
                if not port.is_output and port.links:
                    # grab an existing link by its input end: detach and re-drag from its source
                    li = port.links[0]
                    src = li.src
                    self.graph.disconnect(li.link)
                    port = src
                self._drag = DragLinkItem(port)
                self.addItem(self._drag)
                self._drag.update_to(e.scenePos())
                e.accept()
                return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._drag is not None:
            self._drag.update_to(e.scenePos())
            e.accept()
            return
        if e.buttons() & Qt.LeftButton:
            self._moving = True
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self._drag is not None:
            start = self._drag.port
            self.removeItem(self._drag)
            self._drag = None
            self._finish_link(start, e.scenePos())
            e.accept()
            return
        super().mouseReleaseEvent(e)
        if self._moving:
            self._moving = False
            self.moved.emit()

    def _finish_link(self, start: PortItem, pos: QPointF):
        target = self._port_at(pos)
        if target is None:
            node_item = self._node_at(pos)
            if node_item is None:
                self.linkDroppedOnEmpty.emit(start.node_item.node, start.name, start.is_output, pos)
                return
            target = self._auto_port(start, node_item)
            if target is None:
                self.message.emit("No free compatible port on that block.")
                return
        if target.is_output == start.is_output or target.node_item is start.node_item:
            return
        src, dst = (start, target) if start.is_output else (target, start)
        reason = self.graph.can_connect(src.node_item.node, src.name, dst.node_item.node, dst.name)
        if reason:
            self.message.emit(reason)
            return
        self.graph.connect(src.node_item.node, src.name, dst.node_item.node, dst.name)

    def _auto_port(self, start: PortItem, node_item: NodeItem) -> PortItem | None:
        """Dropping a link on a block body picks its first free compatible port."""
        candidates = node_item.in_ports if start.is_output else node_item.out_ports
        for port in candidates.values():
            if start.is_output and port.links:
                continue
            src, dst = (start, port) if start.is_output else (port, start)
            if self.graph.can_connect(src.node_item.node, src.name, dst.node_item.node, dst.name) is None:
                return port
        return None

    # misc events ---------------------------------------------------------------
    def contextMenuEvent(self, e):
        item = None
        for it in self.items(e.scenePos()):
            if isinstance(it, (NodeItem, LinkItem)):
                item = it
                break
            if isinstance(it, PortItem):
                item = it.node_item
                break
        if item is not None and not item.isSelected():
            self.clearSelection()
            item.setSelected(True)
        self.contextMenuRequested.emit(item, e.scenePos(), e.screenPos())
        e.accept()

    def keyPressEvent(self, e):
        if isinstance(self.focusItem(), QGraphicsProxyWidget):  # typing into an inline editor
            super().keyPressEvent(e)
            return
        if e.key() in (Qt.Key_Delete, Qt.Key_Backspace) and not self.busy:
            self.deleteRequested.emit()
            e.accept()
            return
        super().keyPressEvent(e)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
        else:
            super().dragEnterEvent(e)

    def dragMoveEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
        else:
            super().dragMoveEvent(e)

    def dropEvent(self, e):
        if e.mimeData().hasUrls():
            paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
            if paths:
                self.filesDropped.emit(paths, e.scenePos())
            e.acceptProposedAction()
        else:
            super().dropEvent(e)
