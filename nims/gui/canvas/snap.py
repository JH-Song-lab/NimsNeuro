"""Grid snap while dragging blocks with the mouse (toolbar View ▸ Snap; hold Alt to drag freely).

The block grabbed with the mouse puts its body centre on a grid point (GRID, the dots of the canvas), so the
ports of snapped single-port blocks sit on the same lines and links between them run straight, whatever the
blocks' heights. The other selected blocks and notes move by exactly the same step, so an arrangement made
with Align / Distribute keeps its shape. A note grabbed alone snaps its top-left corner.

Only mouse drags snap: loading a workspace, undo, Align / Tidy up and the arrow keys place blocks exactly.
Blocks inside a moved For-each frame follow the frame as they are.
"""
from __future__ import annotations

from PySide6.QtCore import QPointF, Qt

GRID = 20.0


def _snap(v: float, step: float = GRID) -> float:
    return round(v / step) * step


class GridSnap:
    def __init__(self, on: bool = True):
        self.on = on
        self._start: dict[int, QPointF] = {}   # id(item) -> its position when the drag began
        self._anchor = None                     # the item under the mouse
        self._free = False                      # Alt held at the press

    @staticmethod
    def _offset(item) -> QPointF:
        """The point of the item that lands on the grid, in item coordinates."""
        body = getattr(item, "body", None)
        if body is not None and getattr(item, "node", None) is not None:
            return body.center()
        return QPointF(0, 0)

    def begin(self, anchor, items, modifiers):
        """A left press on a movable item: remember where the dragged items start."""
        self._anchor = anchor
        self._start = {id(i): QPointF(i.pos()) for i in items}
        if anchor is not None:
            self._start.setdefault(id(anchor), QPointF(anchor.pos()))
        self._free = bool(modifiers & Qt.AltModifier)

    def end(self):
        self._start.clear()
        self._anchor = None

    @property
    def active(self) -> bool:
        return self.on and not self._free and self._anchor is not None and bool(self._start)

    def adjust(self, item, value: QPointF) -> QPointF:
        """The position an item being dragged should take instead of `value` (ItemPositionChange)."""
        if not self.active:
            return value
        start = self._start.get(id(item))
        a = self._anchor
        a_start = self._start.get(id(a))
        if start is None or a_start is None:
            return value                       # not part of this drag (e.g. a block inside a moved frame)
        raw = value - start                    # the mouse moved every dragged item by the same amount
        c = self._offset(a)
        target = a_start + raw + c
        snapped = QPointF(_snap(target.x()), _snap(target.y())) - c
        return start + (snapped - a_start)
