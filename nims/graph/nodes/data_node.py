"""Data block: a raw recording (or saved NIMS file) on disk."""
from __future__ import annotations

import os

from nims.core.registry import READERS, find_reader
from nims.data import DataObject

from .base import DONE, IDLE, MISSING, Node


class DataNode(Node):
    type_name = "data"

    def __init__(self, path: str = "", reader: str | None = None, **kw):
        super().__init__(**kw)
        self.path = path
        self.reader = reader
        self.data: DataObject | None = None
        self.cached_summary: dict = {}
        if path and not self.title:
            self.title = os.path.basename(os.path.normpath(path))
        if path and reader is None:
            spec = find_reader(path)
            self.reader = spec.name if spec else None
            if spec and spec.folder and os.path.isfile(path):
                self.path = os.path.dirname(path)

    @property
    def is_folder(self) -> bool:
        spec = READERS.get(self.reader or "")
        return bool(spec and spec.folder)

    def outputs(self):
        return {"out": type(self.data) if self.data is not None else DataObject}

    def load(self) -> DataObject:
        if self.data is None:
            if not os.path.exists(self.path):
                self.set_state(MISSING, f"File not found: {self.path}")
                raise FileNotFoundError(self.path)
            spec = READERS.get(self.reader or "")
            if spec is None:
                raise ValueError(f"No reader for {self.path}")
            self.data = spec.func(self.path)
            self.cached_summary = self.data.summary()
            self.set_state(DONE)
        return self.data

    def unload(self):
        self.data = None
        self.set_state(IDLE)

    def summary(self):
        return self.data.summary() if self.data is not None else dict(self.cached_summary)

    def details(self):
        d = self.data.details() if self.data is not None else dict(self.cached_summary)
        return {"reader": self.reader, "path": self.path, **d}

    def to_dict(self):
        return dict(super().to_dict(), path=self.path, reader=self.reader, summary=self.cached_summary)

    @classmethod
    def from_dict(cls, d):
        n = cls(path=d.get("path", ""), reader=d.get("reader"))
        n._load_common(d)
        n.cached_summary = d.get("summary", {})
        if n.path and not os.path.exists(n.path):
            n.state, n.error = MISSING, f"File not found: {n.path}"
        return n
