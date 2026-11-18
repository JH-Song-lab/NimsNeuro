"""Base block: id, title, position, state, ports, (de)serialization."""
from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..graph import Graph

# node states
IDLE, RUNNING, DONE, STALE, ERROR, MISSING = "idle", "running", "done", "stale", "error", "missing"


def new_id() -> str:
    return uuid.uuid4().hex[:8]


class Node:
    type_name = "node"

    def __init__(self, id: str | None = None, title: str = "", pos=(0.0, 0.0)):
        self.id = id or new_id()
        self.title = title
        self.pos = tuple(pos)
        self.state = IDLE
        self.error = ""
        self.warnings: list[str] = []  # non-fatal messages from the last run (nims.framework.core.warnings)
        self.view_mode = "normal"  # canvas display: "min" (title only), "normal", "max" (everything)
        self.memo = ""  # free text note of the user (tooltip / badge on the canvas)
        self.graph: Graph | None = None

    # ports ----------------------------------------------------------------
    def inputs(self) -> dict[str, type]:
        return {}

    def outputs(self) -> dict[str, type]:
        return {}

    # display ---------------------------------------------------------------
    def summary(self) -> dict:
        return {}

    def details(self) -> dict:
        return self.summary()

    # state -----------------------------------------------------------------
    def set_state(self, state: str, error: str = ""):
        self.state, self.error = state, error
        if self.graph:
            self.graph.emit("node_state", node=self)

    def invalidate(self):
        """Called when something upstream (or this node's settings) changed."""
        if self.state in (DONE, ERROR):
            self.set_state(IDLE)

    def changed(self):
        """Notify that settings of this node changed; invalidates everything downstream."""
        if self.graph:
            self.graph.emit("node_changed", node=self)
            self.graph.invalidate_from(self)

    # serialization ----------------------------------------------------------
    def to_dict(self) -> dict:
        d = {"type": self.type_name, "id": self.id, "title": self.title, "pos": list(self.pos)}
        if self.view_mode != "normal":
            d["view"] = self.view_mode
        if self.memo:
            d["memo"] = self.memo
        return d

    def _load_common(self, d: dict):
        self.id = d["id"]
        self.title = d.get("title", self.title)
        self.pos = tuple(d.get("pos", (0, 0)))
        self.view_mode = d.get("view", "normal") if d.get("view") in ("min", "normal", "max") else "normal"
        self.memo = str(d.get("memo", "") or "")
