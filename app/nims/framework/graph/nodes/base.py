"""Base block: id, title, position, state, ports, (de)serialization."""
from __future__ import annotations

import time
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
        self.run_progress: float | None = None   # 0..1 while running, when the block reports it (set_run_progress)
        self.run_progress_text = ""
        self._progress_t = 0.0
        self.warnings: list[str] = []  # non-fatal messages from the last run (nims.framework.core.warnings)
        self.view_mode = "normal"  # canvas display: "min" (title only), "normal", "max" (everything)
        self.memo = ""  # free text note of the user (tooltip / badge on the canvas)
        self.graph: Graph | None = None

    # ports ----------------------------------------------------------------
    def inputs(self) -> dict[str, type]:
        return {}

    def input_type(self, port: str) -> type | None:
        """Type of an input port a link may go to (None: no such input)."""
        return self.inputs().get(port)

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
        self.run_progress, self.run_progress_text, self._progress_t = None, "", 0.0
        if self.graph:
            self.graph.emit("node_state", node=self)

    PROGRESS_EVERY_S = 0.2   # progress events at most this often (unless it moved by 1 % or more)

    def set_run_progress(self, frac: float, text: str = ""):
        """How far the running block is (0..1), from nims.api progress(); shown on the block and its window.
        Called from the run's thread; the events are throttled."""
        now = time.monotonic()
        old = self.run_progress
        self.run_progress, self.run_progress_text = frac, text
        if old is not None and abs(frac - old) < 0.01 and now - self._progress_t < self.PROGRESS_EVERY_S:
            return
        self._progress_t = now
        if self.graph:
            self.graph.emit("node_progress", node=self)

    def invalidate(self):
        """Called when something upstream (or this node's settings) changed. The types its outputs had are no longer
        known (a link coloured by them would keep a stale colour or mismatch until the next run)."""
        self.out_types = None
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
