"""Scene that mirrors one Graph (the workspace root or a group's inner graph).

Blocks carry inline parameter editors (QGraphicsProxyWidget children): while one of them has
keyboard focus, keys go to the editor (Delete/Backspace do not delete blocks), and clicking
elsewhere on the canvas ends the edit (commits it).

For-each frames: the blocks inside a frame (its inner graph) are shown in the same scene as
ordinary block items drawn over the frame item, so they are edited in place. Block / link items are
keyed by block id across the shown graphs (ids are unique). Membership follows geometry: after a
move / resize, `sync_frames()` moves a block whose centre lies inside a frame into that frame's
inner graph (and out again when it is dragged out); links that would cross the border are removed.
A link drawn from a block inside a frame to a block outside becomes a Loop output (tables only);
links into a frame are refused.
"""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPen
from PySide6.QtWidgets import (QAbstractSpinBox, QComboBox, QGraphicsProxyWidget, QGraphicsScene, QLineEdit,
                               QPlainTextEdit, QTextEdit)

from nims.framework.graph import foreach
from nims.framework.graph import model as M
from nims.framework.graph.graph import GraphError

from .items import DragLinkItem, ForEachItem, LinkItem, NodeItem, NoteItem, PortItem, make_item
from .items.note_item import NoteText
from .snap import GRID, GridSnap

NUDGE = 5     # arrow keys move the selection this far (Shift + arrow: one grid step)


class GraphScene(QGraphicsScene):
    nodeDoubleClicked = Signal(object)                    # Node
    contextMenuRequested = Signal(object, object, object)  # item (NodeItem|LinkItem|NoteItem|None), scenePos, screenPos
    linkDroppedOnEmpty = Signal(object, str, bool, object)  # node, port, is_output, scenePos
    filesDropped = Signal(list, object)                   # paths, scenePos
    deleteRequested = Signal()
    message = Signal(str)
    moved = Signal()
    nudgeRequested = Signal(float, float)   # arrow keys: move the selection by (dx, dy)
    fitRequested = Signal()                 # F: fit the selection in the view
    frameAction = Signal(object, str)                     # ForEachNode, "run"|"stop"|"folder"|"files"|"loaded"|"pattern"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.graph: M.Graph | None = None
        self.node_items: dict[str, NodeItem] = {}
        self.link_items: dict[str, LinkItem] = {}
        self.note_items: dict[str, NoteItem] = {}
        self.busy = False
        self.show_params = True   # inline parameter editors on processor / viewer blocks
        self.snap = GridSnap()    # grid snap while dragging blocks (View ▸ Snap)
        self._drag: DragLinkItem | None = None
        self._moving = False
        self.setSceneRect(QRectF(-5000, -5000, 10000, 10000))
        self.moved.connect(self.sync_frames)  # first slot: membership is settled before the undo step

    # graph <-> items ----------------------------------------------------------
    def set_graph(self, graph: M.Graph):
        self.end_editing()  # commit a pending inline edit before its block item goes away
        self.clear()
        self.node_items.clear()
        self.link_items.clear()
        self.note_items.clear()
        self._drag = None
        self.graph = graph
        for g in self.shown_graphs():
            for n in g.nodes.values():
                self._add_node_item(n)
        for g in self.shown_graphs():
            for l in g.links.values():
                self._add_link_item(l)
            for note in g.notes.values():
                self._add_note_item(note)

    # graphs shown here: the scene's graph + the inner graphs of its For-each frames -------------
    def frames(self) -> list[M.ForEachNode]:
        if self.graph is None:
            return []
        return [n for n in self.graph.nodes.values() if isinstance(n, M.ForEachNode)]

    def shown_graphs(self) -> list[M.Graph]:
        return [self.graph] + [f.inner for f in self.frames()] if self.graph is not None else []

    def is_shown(self, g) -> bool:
        if g is None or self.graph is None:
            return False
        if g is self.graph:
            return True
        parent = getattr(g, "parent", None)
        return isinstance(parent, M.ForEachNode) and parent.graph is self.graph

    def frame_at(self, pos: QPointF) -> M.ForEachNode | None:
        """The frame whose rectangle contains the scene position (topmost first)."""
        for f in reversed(self.frames()):
            item = self.node_items.get(f.id)
            if isinstance(item, ForEachItem) and item.frame_rect().contains(pos):
                return f
        return None

    def graph_at(self, pos: QPointF) -> M.Graph:
        """Graph a block placed at `pos` belongs to (a frame's inner graph, or the scene's graph)."""
        f = self.frame_at(pos)
        return f.inner if f is not None else self.graph

    def link_graph(self, link: M.Link) -> M.Graph | None:
        for g in self.shown_graphs():
            if g.links.get(link.id) is link:
                return g
        return None

    def _add_frame_members(self, frame: M.ForEachNode):
        for n in frame.inner.nodes.values():
            if n.id not in self.node_items:
                self._add_node_item(n)
        for l in frame.inner.links.values():
            if l.id not in self.link_items:
                self._add_link_item(l)
        for note in frame.inner.notes.values():
            if note.id not in self.note_items:
                self._add_note_item(note)

    def _remove_node_item(self, node_id: str):
        item = self.node_items.pop(node_id, None)
        if item:
            for port in list(item.in_ports.values()) + list(item.out_ports.values()):
                for li in list(port.links):
                    self._remove_link_item(li.link.id)
            self.removeItem(item)
        return item

    def sync_frames(self) -> int:
        """Membership by geometry (see the module docstring). Returns the number of removed links."""
        frames = self.frames()
        if not frames:
            return 0
        if self.busy:  # a run is using the graphs; membership is settled after it (see sync after run)
            return 0
        moves: dict[tuple, list[str]] = {}
        graphs = {id(g): g for g in self.shown_graphs()}
        for g in list(graphs.values()):
            for n in list(g.nodes.values()):
                if not foreach.can_be_member(n) or foreach.is_fixed_member(n):
                    continue
                item = self.node_items.get(n.id)
                if item is None:
                    continue
                c = item.mapToScene(item.body.center())
                own = g.parent if isinstance(g.parent, M.ForEachNode) else None
                own_item = self.node_items.get(own.id) if own is not None else None
                if own_item is not None and own_item.frame_rect().contains(c):
                    continue  # still inside its own frame (frames may overlap)
                target = self.frame_at(c)
                tg = target.inner if target is not None else self.graph
                if tg is not g:
                    moves.setdefault((id(g), id(tg)), []).append(n.id)
        removed = 0
        notes: list[str] = []
        if moves:
            selected = {i.node.id for i in self.selectedItems() if isinstance(i, NodeItem)}
            for (src, dst), ids in moves.items():
                removed += len(foreach.move_nodes(graphs[src], graphs[dst], ids, notes))
            for nid in selected:
                item = self.node_items.get(nid)
                if item is not None:
                    item.setSelected(True)
            if removed:
                self.message.emit(f"Removed {removed} link(s) that crossed the For-each frame border "
                                  "(results leave a frame only through its Loop output blocks).")
            if notes:
                self.message.emit("; ".join(notes))
        for f in frames:
            item = self.node_items.get(f.id)
            if isinstance(item, ForEachItem):
                item.fit_members()
        return removed

    def _add_note_item(self, note: M.Note) -> NoteItem:
        item = NoteItem(note)
        self.addItem(item)
        self.note_items[note.id] = item
        return item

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
        if isinstance(focus, NoteText):
            focus.note_item.finish_edit()
            return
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
        if not self.is_shown(g):
            # an event inside a group shown in this scene (or in a frame): refresh the group block
            parent = getattr(g, "parent", None)
            while parent is not None and parent.id not in self.node_items:
                parent = parent.graph.parent if parent.graph else None
            if parent is not None and self.is_shown(parent.graph):
                self.node_items[parent.id].refresh()
            return
        frame = g.parent if g is not self.graph else None  # event inside a frame shown here
        if event == "node_added":
            n = kw["node"]
            if n.id not in self.node_items:
                self._add_node_item(n)
            if isinstance(n, M.ForEachNode):
                self._add_frame_members(n)
        elif event == "node_removed":
            n = kw["node"]
            if isinstance(n, M.ForEachNode):
                for nid in list(n.inner.nodes):
                    self._remove_node_item(nid)
                for nid in list(n.inner.notes):
                    item = self.note_items.pop(nid, None)
                    if item:
                        self.removeItem(item)
            if self.node_items.get(n.id) is not None and self.node_items[n.id].node is n:
                self._remove_node_item(n.id)
        elif event in ("foreach_progress", "node_types"):
            self._refresh_ids([kw["node"].id])
        elif event == "link_added":
            # ports first: the link may go to a port drawn only once it is used (e.g. "in1.2" of a grouped input)
            self._refresh_ids([kw["link"].src, kw["link"].dst])
            if kw["link"].id not in self.link_items:
                self._add_link_item(kw["link"])
        elif event == "link_removed":
            self._remove_link_item(kw["link"].id)
            self._refresh_ids([kw["link"].src, kw["link"].dst])
        elif event in ("node_state", "node_changed"):
            self._refresh_ids([kw["node"].id])
        elif event == "node_progress":   # only the progress bar and its % change: repaint
            item = self.node_items.get(kw["node"].id)
            if item:
                item.update()
        elif event == "note_added":
            if kw["note"].id not in self.note_items:
                self._add_note_item(kw["note"])
        elif event == "note_removed":
            item = self.note_items.pop(kw["note"].id, None)
            if item:
                self.removeItem(item)
        elif event == "note_changed":
            item = self.note_items.get(kw["note"].id)
            if item:
                item.refresh()
        elif event == "invalidated":
            self._refresh_ids(kw["nodes"])
        if frame is not None and frame.id in self.node_items and event in (
                "node_added", "node_removed", "node_changed", "link_added", "link_removed"):
            self._refresh_ids([frame.id])  # its ports / summary follow the blocks inside

    def _refresh_ids(self, ids):
        for i in ids:
            item = self.node_items.get(i)
            if item:
                item.refresh()
                # ports may have changed (e.g. sink output type); re-attach links
        self._reattach_links()
        # a block that ran knows its outputs' actual types: its links and the inputs they feed take that colour
        ids = set(ids)
        for li in self.link_items.values():
            if li.link.src in ids or li.link.dst in ids:
                li.update()
                li.dst.update()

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

    def selected_notes(self) -> list[M.Note]:
        return [i.note for i in self.selectedItems() if isinstance(i, NoteItem)]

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
        elif isinstance(focus, NoteText) and focus not in self.items(e.scenePos()):
            focus.note_item.finish_edit()
        if e.button() == Qt.LeftButton and not self.busy:
            port = self._port_at(e.scenePos())
            if port is not None:
                if not port.is_output and port.links:
                    # grab an existing link by its input end: detach and re-drag from its source
                    li = port.links[0]
                    src = li.src
                    g = self.link_graph(li.link) or self.graph
                    g.disconnect(li.link)
                    port = src
                self._drag = DragLinkItem(port)
                self.addItem(self._drag)
                self._drag.update_to(e.scenePos())
                e.accept()
                return
        super().mousePressEvent(e)
        if e.button() == Qt.LeftButton:
            hits = self.items(e.scenePos())
            anchor = next((it for it in hits if isinstance(it, (NodeItem, NoteItem))), None)
            if hits and isinstance(hits[0], QGraphicsProxyWidget):
                anchor = None   # pressing into a parameter editor never drags the block
            moving = [i for i in self.selectedItems() if isinstance(i, (NodeItem, NoteItem))]
            self.snap.begin(anchor, moving, e.modifiers())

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
        self.snap.end()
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
        s, d = src.node_item.node, dst.node_item.node
        if s.graph is not d.graph:
            self._connect_across(s, src.name, d, dst.name)
            return
        reason = s.graph.can_connect(s, src.name, d, dst.name)
        if reason:
            self.message.emit(reason)
            return
        s.graph.connect(s, src.name, d, dst.name)

    def _connect_across(self, s: M.Node, sp: str, d: M.Node, dp: str):
        """A link between a block inside a frame and one outside it."""
        frame = s.graph.parent if s.graph is not None else None
        if isinstance(frame, M.ForEachNode) and frame.graph is d.graph:
            try:
                foreach.connect_out(frame, s, sp, d, dp)
            except GraphError as e:
                self.message.emit(str(e))
            return
        self.message.emit("Links cannot enter a For-each frame: the blocks inside get their data from its "
                          "'Current file' block (or from data blocks placed inside the frame).")

    def _auto_port(self, start: PortItem, node_item: NodeItem) -> PortItem | None:
        """Dropping a link on a block body picks its first free compatible port."""
        candidates = node_item.in_ports if start.is_output else node_item.out_ports
        g = start.node_item.node.graph or self.graph
        for port in candidates.values():
            if start.is_output and port.links:
                continue
            src, dst = (start, port) if start.is_output else (port, start)
            if g.can_connect(src.node_item.node, src.name, dst.node_item.node, dst.name) is None:
                return port
        return None

    # misc events ---------------------------------------------------------------
    def contextMenuEvent(self, e):
        item = None
        for it in self.items(e.scenePos()):
            if isinstance(it, (NodeItem, LinkItem, NoteItem)):
                item = it
                break
            if isinstance(it, NoteText):
                item = it.note_item
                break
            if isinstance(it, PortItem):
                item = it.node_item
                break
        if item is not None and not item.isSelected():
            self.clearSelection()
            item.setSelected(True)
        self.contextMenuRequested.emit(item, e.scenePos(), e.screenPos())
        e.accept()

    def _typing(self) -> bool:
        """Is a text field / number box on the canvas (an inline editor, a frame header box) or a note being typed
        into? A widget on the canvas that merely has focus (e.g. a frame header after a click on its title) is not:
        Delete, arrows, … then act on the selected blocks."""
        item = self.focusItem()
        if isinstance(item, NoteText):
            return True
        if not isinstance(item, QGraphicsProxyWidget) or item.widget() is None:
            return False
        w = item.widget().focusWidget() or item.widget()
        return isinstance(w, (QLineEdit, QAbstractSpinBox, QTextEdit, QPlainTextEdit)) or \
            (isinstance(w, QComboBox) and w.isEditable())

    def keyPressEvent(self, e):
        if self._typing():
            super().keyPressEvent(e)
            return
        if e.key() in (Qt.Key_Delete, Qt.Key_Backspace) and not self.busy:
            self.deleteRequested.emit()
            e.accept()
            return
        arrows = {Qt.Key_Left: (-1, 0), Qt.Key_Right: (1, 0), Qt.Key_Up: (0, -1), Qt.Key_Down: (0, 1)}
        if e.key() in arrows and self.selectedItems() and not e.modifiers() & (Qt.ControlModifier | Qt.AltModifier):
            step = GRID if e.modifiers() & Qt.ShiftModifier else NUDGE
            dx, dy = arrows[e.key()]
            self.nudgeRequested.emit(dx * step, dy * step)
            e.accept()
            return
        if e.key() == Qt.Key_F and not e.modifiers():
            self.fitRequested.emit()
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
