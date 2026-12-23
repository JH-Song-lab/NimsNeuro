"""Sticky notes on the canvas (toolbar "Note", right-click "Add note") and the short memo of a block."""
from __future__ import annotations

from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QInputDialog, QMenu

from nims.framework.graph import model as M
from nims.framework.graph.note import DEFAULT_SIZE

from .. import icons
from .common import _snap

COLOR_LABEL = {"yellow": "Yellow", "blue": "Blue", "green": "Green", "pink": "Pink", "grey": "Grey"}


class NoteActions:
    def add_note(self, pos: QPointF | None = None, text: str = "", edit: bool = True) -> M.Note:
        """Place a sticky note (at the view centre when no position is given) and start typing."""
        if pos is None:
            c = self.view.center_scene_pos()
            pos = QPointF(c.x() - DEFAULT_SIZE[0] / 2, c.y() - DEFAULT_SIZE[1] / 2)
        note = self.graph.add_note(M.Note(text=text, pos=_snap(pos)))
        self.scene.clearSelection()
        item = self.scene.note_items.get(note.id)
        if item is not None:
            item.setSelected(True)
            if edit:
                self.view.setFocus()
                item.start_edit()
        return note

    def edit_note(self, note: M.Note):
        item = self.scene.note_items.get(note.id)
        if item is not None:
            self.view.setFocus()
            item.start_edit()

    def set_note_color(self, note: M.Note, color: str):
        if note.id in self.graph.notes:
            self.graph.update_note(note, color=color)

    def delete_note(self, note: M.Note):
        if note.id in self.graph.notes:
            self.graph.remove_note(note)

    def _note_menu(self, menu: QMenu, note: M.Note):
        menu.addAction(icons.note(), "Edit text", lambda: self.edit_note(note))
        colors = menu.addMenu("Color")
        for c in M.NOTE_COLORS:
            a = colors.addAction(COLOR_LABEL.get(c, c), lambda c=c: self.set_note_color(note, c))
            a.setCheckable(True)
            a.setChecked(note.color == c)
        menu.addSeparator()
        menu.addAction("Delete note", lambda: self.delete_note(note))

    # block memo ----------------------------------------------------------------------------
    def edit_memo(self, node: M.Node):
        """A short free-text memo on a block (shown as a small badge and in the tooltip)."""
        text, ok = QInputDialog.getMultiLineText(self, "Block memo", f"Memo for '{node.title}':",
                                                 getattr(node, "memo", ""))
        if ok and text.strip() != node.memo:
            node.memo = text.strip()
            if node.graph is not None:
                node.graph.emit("node_changed", node=node)
