"""Arranging blocks on the canvas: align, distribute, tidy up, nudge, select a chain, fit the selection.

    Align in a row      (Ctrl+Shift+H)  same height as the leftmost selected block: links between them run straight
    Align in a column   (Ctrl+Shift+V)  same x (centre) as the topmost selected block
    Distribute horizontally / vertically   equal gaps between the selected blocks (at least MIN_GAP)
    Tidy up             (Ctrl+Shift+L)  the selected blocks in columns by their order in the pipeline (left to
                                        right: a block's column is after every selected block feeding it)
    Arrow keys          move the selection by 5 (with Shift: 20) — handled by the scene
    F                   fit the selection in the view (nothing selected: everything)
    Select upstream / downstream / whole chain   from the selected blocks, along the links

Blocks are aligned by their body (the triangle / box), so ports and links line up; notes and For-each frames
move with the rest (a frame takes its blocks along). Every arrangement is one undo step.
"""
from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QAction, QKeySequence

from nims.framework.graph import model as M

from ..canvas.items import NodeItem, NoteItem

MIN_GAP = 30.0
COL_GAP = 70.0
ROW_GAP = 30.0


def _body(item) -> QRectF:
    """Scene rectangle used for aligning: a block's body, a note's whole box."""
    if isinstance(item, NodeItem):
        return item.mapRectToScene(item.body)
    return item.sceneBoundingRect()


class ArrangeActions:
    def _setup_arrange_actions(self):
        """Canvas-only shortcuts (they do not fire while the log or another panel has the focus)."""
        def act(text, slot, key=None, tip=""):
            a = QAction(text, self.view)
            a.triggered.connect(lambda _=False: slot())
            if key:
                a.setShortcut(QKeySequence(key))
                a.setShortcutContext(Qt.WidgetWithChildrenShortcut)
                self.view.addAction(a)
            a.setToolTip(f"{tip or text}" + (f"  ({key})" if key else ""))
            return a
        self.arrange_actions = [
            act("Align in a row", self.align_row, "Ctrl+Shift+H",
                "Put the selected blocks at the height of the leftmost one (links run straight)"),
            act("Align in a column", self.align_column, "Ctrl+Shift+V",
                "Put the selected blocks under the topmost one"),
            None,
            act("Distribute horizontally", lambda: self.distribute(horizontal=True), None,
                "Equal gaps between the selected blocks, left to right"),
            act("Distribute vertically", lambda: self.distribute(horizontal=False), None,
                "Equal gaps between the selected blocks, top to bottom"),
            None,
            act("Tidy up", self.tidy_up, "Ctrl+Shift+L",
                "Lay the selected blocks out left to right in pipeline order (nothing selected: every block)"),
            None,
            act("Select upstream", lambda: self.select_chain(up=True, down=False), None,
                "Add every block that feeds the selection"),
            act("Select downstream", lambda: self.select_chain(up=False, down=True), None,
                "Add every block fed by the selection"),
            act("Select whole chain", lambda: self.select_chain(up=True, down=True), None,
                "Add every block connected to the selection"),
            None,
            act("Fit selection", self.fit_selection, None, "Zoom to the selected blocks (F)"),
        ]

    def fill_arrange_menu(self, menu):
        for a in self.arrange_actions:
            if a is None:
                menu.addSeparator()
            else:
                menu.addAction(a)

    # helpers ---------------------------------------------------------------------------------------
    def _arrange_items(self) -> list:
        """Selected blocks and notes; a block inside a selected frame moves with its frame instead."""
        items = [i for i in self.scene.selectedItems() if isinstance(i, (NodeItem, NoteItem))]
        frames = {i.node.id for i in items if isinstance(i, NodeItem) and isinstance(i.node, M.ForEachNode)}
        out = []
        for i in items:
            if isinstance(i, NodeItem):
                g = i.node.graph
                if g is not None and isinstance(g.parent, M.ForEachNode) and g.parent.id in frames:
                    continue
                if isinstance(i.node, M.CurrentFileNode):
                    continue
            out.append(i)
        return out

    def _moved(self, n: int):
        if n:
            self.scene.sync_frames()
            self.scene.moved.emit()   # dirty + one undo step

    @staticmethod
    def _shift(item, dx: float, dy: float) -> bool:
        if abs(dx) < 0.01 and abs(dy) < 0.01:
            return False
        if isinstance(item, NodeItem) and isinstance(item.node, M.ForEachNode):
            for m in item.member_items():   # members not selected follow their frame by themselves
                if m.isSelected():
                    m.moveBy(dx, dy)
        item.moveBy(dx, dy)
        return True

    def _need(self, items, n: int, what: str) -> bool:
        if len(items) < n:
            self.statusBar().showMessage(f"Select at least {n} blocks to {what}.", 3000)
            return False
        return self._guard()

    # align / distribute -------------------------------------------------------------------------------
    def align_row(self):
        items = self._arrange_items()
        if not self._need(items, 2, "align"):
            return
        ref = min(items, key=lambda i: _body(i).left())
        y = _body(ref).center().y()
        self._moved(sum(self._shift(i, 0, y - _body(i).center().y()) for i in items))

    def align_column(self):
        items = self._arrange_items()
        if not self._need(items, 2, "align"):
            return
        ref = min(items, key=lambda i: _body(i).top())
        x = _body(ref).center().x()
        self._moved(sum(self._shift(i, x - _body(i).center().x(), 0) for i in items))

    def distribute(self, horizontal: bool = True):
        items = self._arrange_items()
        if not self._need(items, 3, "distribute"):
            return
        key = (lambda r: r.left()) if horizontal else (lambda r: r.top())
        size = (lambda r: r.width()) if horizontal else (lambda r: r.height())
        items.sort(key=lambda i: key(i.sceneBoundingRect()))
        rects = [i.sceneBoundingRect() for i in items]
        first, last = rects[0], rects[-1]
        span = (last.right() - first.left()) if horizontal else (last.bottom() - first.top())
        gap = max(MIN_GAP, (span - sum(size(r) for r in rects)) / (len(rects) - 1))
        pos = key(first)
        moved = 0
        for i, r in zip(items, rects):
            d = pos - key(r)
            moved += self._shift(i, d, 0) if horizontal else self._shift(i, 0, d)
            pos += size(r) + gap
        self._moved(moved)

    # tidy up ---------------------------------------------------------------------------------------------
    def tidy_up(self):
        if not self._guard():
            return
        items = [i for i in self._arrange_items() if isinstance(i, NodeItem)
                 and not isinstance(i.node, M.ForEachNode)]
        if not items:   # nothing selected: the blocks of the canvas (not those inside frames)
            items = [self.scene.node_items[n.id] for n in self.graph.nodes.values()
                     if n.id in self.scene.node_items and not isinstance(n, (M.ForEachNode, M.CurrentFileNode))]
        moved = 0
        by_graph: dict[int, list] = {}
        for i in items:
            by_graph.setdefault(id(i.node.graph), []).append(i)
        for group in by_graph.values():
            moved += self._tidy(group)
        self._moved(moved)

    def _tidy(self, items: list) -> int:
        if len(items) < 2:
            return 0
        g = items[0].node.graph
        ids = {i.node.id for i in items}
        feeds: dict[str, list[str]] = {nid: [] for nid in ids}
        for link in g.links.values():
            if link.src in ids and link.dst in ids:
                feeds[link.dst].append(link.src)
        depth: dict[str, int] = {}

        def col(nid, seen=()):
            if nid not in depth:
                if nid in seen:   # a loop (not possible in a pipeline, but never recurse forever)
                    return 0
                depth[nid] = max((col(s, seen + (nid,)) + 1 for s in feeds[nid]), default=0)
            return depth[nid]
        for nid in ids:
            col(nid)
        rects = {i.node.id: i.sceneBoundingRect() for i in items}
        left = min(r.left() for r in rects.values())
        top = min(r.top() for r in rects.values())
        columns: dict[int, list] = {}
        for i in items:
            columns.setdefault(depth[i.node.id], []).append(i)
        moved, x = 0, left
        for c in sorted(columns):
            members = sorted(columns[c], key=lambda i: _body(i).center().y())
            width = max(rects[i.node.id].width() for i in members)
            y = top
            for i in members:
                r = rects[i.node.id]
                moved += self._shift(i, x + (width - r.width()) / 2 - r.left(), y - r.top())
                y += r.height() + ROW_GAP
            x += width + COL_GAP
        return moved

    # selection ------------------------------------------------------------------------------------------
    def select_chain(self, up: bool, down: bool):
        start = [n for n in self.scene.selected_nodes() if n.graph is not None]
        if not start:
            self.statusBar().showMessage("Select a block first.", 3000)
            return
        found = {n.id: n for n in start}
        todo = list(start)
        while todo:
            n = todo.pop()
            for link in n.graph.links.values():
                nxt = []
                if up and link.dst == n.id:
                    nxt.append(link.src)
                if down and link.src == n.id:
                    nxt.append(link.dst)
                for nid in nxt:
                    m = n.graph.nodes.get(nid)
                    if m is not None and m.id not in found:
                        found[m.id] = m
                        todo.append(m)
        for nid in found:
            item = self.scene.node_items.get(nid)
            if item is not None:
                item.setSelected(True)
        self.statusBar().showMessage(f"{len(found)} block(s) selected.", 3000)

    def fit_selection(self):
        rect = QRectF()
        for i in self.scene.selectedItems():
            if isinstance(i, (NodeItem, NoteItem)):
                rect = rect.united(i.sceneBoundingRect())
        if rect.isNull():
            self.view.fit_all()
            return
        self.view.fit_rect(rect)

    def nudge_selected(self, dx: float, dy: float):
        if self.busy:
            return
        items = self._arrange_items()
        self._moved(sum(self._shift(i, dx, dy) for i in items))

