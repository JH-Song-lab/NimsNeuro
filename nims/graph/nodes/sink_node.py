"""Result block: RAM (keep in memory) or Save (also write a .npz file)."""
from __future__ import annotations

import os

from nims.data import DataObject

from .base import DONE, ERROR, IDLE, MISSING, STALE, Node


class SinkNode(Node):
    """RAM: keep the result in memory. SAVE: also write it to `path` (.npz)."""

    type_name = "sink"
    RAM, SAVE = "ram", "save"

    def __init__(self, mode: str = "ram", path: str = "", **kw):
        super().__init__(**kw)
        self.mode = mode
        self.path = path
        self.result: DataObject | None = None
        self.result_fp: str | None = None   # fingerprint of the pipeline that produced `result`/the file
        self.cached_summary: dict = {}
        if not self.title:
            self.title = "RAM" if mode == self.RAM else (os.path.basename(path) or "Save")

    def inputs(self):
        return {"in": DataObject}

    def outputs(self):
        t = type(self.result) if self.result is not None else None
        if t is None and self.graph:
            t = self.graph.upstream_type(self, "in")
        return {"out": t or DataObject}

    @property
    def has_file(self) -> bool:
        return self.mode == self.SAVE and bool(self.path) and os.path.exists(self.path)

    def invalidate(self):
        if self.result is not None or self.has_file or self.state in (DONE, ERROR):
            self.set_state(STALE)

    def store(self, result: DataObject, fp: str | None = None):
        self.result = result
        self.result_fp = fp
        self.cached_summary = result.summary()
        if self.mode == self.SAVE:
            if not self.path:
                raise ValueError("Save block has no file path.")
            if not self.path.lower().endswith(".npz"):
                self.path += ".npz"
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            result.save(self.path)
        self.set_state(DONE)

    def load_saved(self) -> DataObject:
        self.result = DataObject.load(self.path)
        self.cached_summary = self.result.summary()
        return self.result

    def clear(self):
        self.result = None
        self.set_state(STALE if self.has_file else IDLE)

    def summary(self):
        s = self.result.summary() if self.result is not None else dict(self.cached_summary)
        if self.result is None and s:
            s["held"] = "on disk" if self.has_file else "not in memory"
        return s

    def details(self):
        d = self.result.details() if self.result is not None else self.summary()
        return {"mode": self.mode, "path": self.path or "-", **d}

    def to_dict(self):
        return dict(super().to_dict(), mode=self.mode, path=self.path, summary=self.cached_summary,
                    saved=self.mode == self.SAVE and self.state == DONE,
                    result_fp=self.result_fp if self.mode == self.SAVE else None)

    @classmethod
    def from_dict(cls, d):
        n = cls(mode=d.get("mode", "ram"), path=d.get("path", ""))
        n._load_common(d)
        n.cached_summary = d.get("summary", {})
        n.result_fp = d.get("result_fp")
        if n.mode == cls.SAVE and n.path:
            if not os.path.exists(n.path):
                n.state, n.error = MISSING, "Output file missing; run again to regenerate."
            elif d.get("saved"):
                n.state = DONE
            else:
                n.state = STALE
        return n
