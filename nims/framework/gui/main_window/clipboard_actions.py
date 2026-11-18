"""Copy / Cut / Paste / Duplicate blocks on the canvas (Ctrl+C / Ctrl+X / Ctrl+V / Ctrl+D).

What is copied: the selected blocks with every parameter, the links *between* them (a copied chain stays
connected; links to blocks that were not copied are left out) and the selected notes. The copy goes to the
system clipboard as JSON (MIME type below), so it can be pasted into another workspace or another NIMS window.

Paste puts the copy with its top-left corner at the mouse (or in the middle of the view when the mouse is
elsewhere; pasting again shifts each copy a little). Blocks landing in a For-each frame join it. Copies of
Save blocks get a "_copy" file name and are not marked as saved; copies hold no results.
Not copied: a frame's "Current file" block (one per frame) and group input / output ports.

While a parameter field or a note is being typed in, these keys act on the text instead.
"""
from __future__ import annotations

import copy
import json
import os

from PySide6.QtCore import QMimeData, QPointF, Qt
from PySide6.QtGui import QAction, QCursor, QKeyEvent, QKeySequence
from PySide6.QtWidgets import QApplication, QGraphicsProxyWidget

from nims.framework.graph import foreach
from nims.framework.graph import model as M
from nims.framework.graph.graph import GraphError

from ..canvas.items.note_item import NoteText

MIME = "application/x-nims-blocks"
FORMAT = "nims-blocks/1"
NOT_COPIED = (M.CurrentFileNode, M.GroupInputNode, M.GroupOutputNode)
PASTE_STEP = 30.0


class ClipboardActions:
    _clip_local: dict | None = None
    _paste_count = 0

    def _setup_clipboard_actions(self):
        """Ctrl+C / X / V / A act on the canvas only while it has the focus (the log and other panels keep
        their own copy / paste)."""
        self.clip_actions = {}
        for name, text, key, slot, tip in (
                ("copy", "Copy", QKeySequence.Copy, self.copy_selected,
                 "Copy the selected blocks with their parameters and the links between them"),
                ("cut", "Cut", QKeySequence.Cut, self.cut_selected, "Copy the selected blocks and delete them"),
                ("paste", "Paste", QKeySequence.Paste, self.paste, "Paste the copied blocks at the mouse"),
                ("duplicate", "Duplicate", QKeySequence("Ctrl+D"), self.duplicate_selected,
                 "Copy and paste the selected blocks in one step (links between them kept)"),
                ("select_all", "Select all", QKeySequence.SelectAll, self._select_all, "Select every block")):
            a = QAction(text, self.view)
            a.setShortcut(key)
            a.setShortcutContext(Qt.WidgetWithChildrenShortcut)
            a.setToolTip(f"{tip}  ({QKeySequence(key).toString(QKeySequence.NativeText)})")
            a.triggered.connect(lambda _=False, s=slot, k=key: self._unless_typing(k, s))
            self.view.addAction(a)
            self.clip_actions[name] = a

    def _unless_typing(self, key, slot):
        """A field / note being edited gets the key as usual; otherwise the canvas action runs."""
        target = self._text_target()
        if target is None:
            slot()
            return
        seq = QKeySequence(key)[0]
        ev = QKeyEvent(QKeyEvent.KeyPress, seq.key(), seq.keyboardModifiers())
        if isinstance(target, NoteText):
            self.scene.sendEvent(target, ev)
        else:
            QApplication.sendEvent(target, ev)

    def _text_target(self):
        focus = self.scene.focusItem()
        if isinstance(focus, NoteText):
            return focus
        if isinstance(focus, QGraphicsProxyWidget) and focus.widget() is not None:
            return focus.widget().focusWidget() or focus.widget()
        return None

    # payload --------------------------------------------------------------------------------------
    def _selection_payload(self) -> dict | None:
        nodes = [n for n in self.scene.selected_nodes() if not isinstance(n, NOT_COPIED)]
        notes = self.scene.selected_notes()
        if not nodes and not notes:
            return None
        ids = {n.id for n in nodes}
        links = []
        for g in {id(n.graph): n.graph for n in nodes if n.graph is not None}.values():
            links += [l.to_dict() for l in g.links.values() if l.src in ids and l.dst in ids]
        return {"format": FORMAT, "nodes": [n.to_dict() for n in nodes], "links": links,
                "notes": [nt.to_dict() for nt in notes]}

    @staticmethod
    def _payload_origin(payload: dict) -> QPointF:
        pts = [d["pos"] for d in payload["nodes"] + payload["notes"] if d.get("pos")]
        if not pts:
            return QPointF(0, 0)
        return QPointF(min(p[0] for p in pts), min(p[1] for p in pts))

    # actions --------------------------------------------------------------------------------------
    def copy_selected(self) -> bool:
        payload = self._selection_payload()
        if payload is None:
            self.statusBar().showMessage("Select blocks to copy.", 3000)
            return False
        self._clip_local = payload
        self._paste_count = 0
        mime = QMimeData()
        text = json.dumps(payload)
        mime.setData(MIME, text.encode("utf-8"))
        mime.setText(text)
        QApplication.clipboard().setMimeData(mime)
        n, k = len(payload["nodes"]), len(payload["links"])
        self.statusBar().showMessage(f"Copied {n} block(s)" + (f" and {k} link(s)" if k else "")
                                     + " — Ctrl+V to paste.", 4000)
        return True

    def cut_selected(self):
        if self._guard() and self.copy_selected():
            self.delete_selected()

    def _clipboard_payload(self) -> dict | None:
        mime = QApplication.clipboard().mimeData()
        raw = None
        if mime is not None and mime.hasFormat(MIME):
            raw = bytes(mime.data(MIME)).decode("utf-8")
        elif mime is not None and mime.hasText() and FORMAT in mime.text()[:200]:
            raw = mime.text()
        if raw:
            try:
                payload = json.loads(raw)
                if payload.get("format") == FORMAT:
                    return payload
            except (ValueError, AttributeError):
                pass
        return self._clip_local

    def paste(self, at: QPointF | None = None):
        if not self._guard():
            return
        payload = self._clipboard_payload()
        if not payload:
            self.statusBar().showMessage("Nothing to paste: copy blocks first (Ctrl+C).", 3000)
            return
        if at is None:
            view_pos = self.view.mapFromGlobal(QCursor.pos())
            if self.view.viewport().rect().contains(view_pos):
                at = self.view.mapToScene(view_pos)
                self._paste_count = 0
            else:
                self._paste_count += 1
                step = PASTE_STEP * self._paste_count
                at = self.view.center_scene_pos() + QPointF(step - 100, step - 60)
        o = self._payload_origin(payload)
        self.paste_payload(payload, (at.x() - o.x(), at.y() - o.y()))

    def duplicate_selected(self):
        if not self._guard():
            return
        payload = self._selection_payload()
        if payload is None:
            return
        frames = [d for d in payload["nodes"] if d["type"] == M.ForEachNode.type_name]
        # a frame's copy goes below it; blocks go a little down and right
        offset = (0.0, max(d["size"][1] for d in frames) + 60.0) if frames else (40.0, 40.0)
        self.paste_payload(payload, offset)

    def paste_payload(self, payload: dict, offset: tuple[float, float]) -> list[M.Node]:
        """Add a copy of the payload shifted by `offset`; returns the new blocks (selected afterwards)."""
        dx, dy = offset
        made: dict[str, M.Node] = {}
        for src in payload["nodes"]:
            d = copy.deepcopy(src)
            old_id = d["id"]
            d["id"] = M.new_id()
            target = self.graph
            if d["type"] == M.ForEachNode.type_name:
                d["inner"] = foreach.reid_dict(d["inner"])
                node = M.node_from_dict(d)
                node.move_by(dx, dy)
            else:
                d["pos"] = [d["pos"][0] + dx, d["pos"][1] + dy]
                if d["type"] == M.SinkNode.type_name:
                    d["saved"] = False
                    d["summary"] = {}
                    if d.get("path"):
                        stem, ext = os.path.splitext(d["path"])
                        d["path"] = f"{stem}_copy{ext}"
                if d["type"] == M.GroupNode.type_name:
                    d["inner"] = foreach.reid_dict(d["inner"])
                if d["type"] == M.LoopOutputNode.type_name:   # belongs inside a frame: the one it lands in
                    frame = self.scene.frame_at(QPointF(*d["pos"]))
                    if frame is None:
                        continue
                    target = frame.inner
                    d["name"] = d["title"] = frame.free_output_name(d.get("name", "table"))
                node = M.node_from_dict(d)
            made[old_id] = target.add_node(node)
        dropped = 0
        for ld in payload["links"]:
            s, t = made.get(ld["src"]), made.get(ld["dst"])
            if s is None or t is None or s.graph is not t.graph:
                dropped += 1
                continue
            try:
                s.graph.connect(s, ld["src_port"], t, ld["dst_port"])
            except GraphError:
                dropped += 1
        notes = []
        for nd in payload["notes"]:
            nd = dict(copy.deepcopy(nd), id=M.new_id())
            nd["pos"] = [nd["pos"][0] + dx, nd["pos"][1] + dy]
            notes.append(self.graph.add_note(M.Note.from_dict(nd)))
        if made and self.scene.frames():
            self.scene.sync_frames()   # copies landing in / out of a For-each frame join / leave it
        self.scene.clearSelection()
        for n in made.values():
            item = self.scene.node_items.get(n.id)
            if item is not None:
                item.setSelected(True)
        for n in notes:
            item = self.scene.note_items.get(n.id)
            if item is not None:
                item.setSelected(True)
        if dropped:
            self.log(f"paste: {dropped} link(s) could not be restored")
        return list(made.values())

