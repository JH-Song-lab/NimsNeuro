"""Data block: a raw recording (or saved NIMS file) on disk.

Only metadata is read when the block is placed (reader probe). The samples are loaded the
first time a downstream block or viewer actually needs them.
"""
from __future__ import annotations

import os
import threading

from nims.framework.core.registry import READERS, find_reader
from nims.framework.datatype import DATA_TYPES, DataObject, to_jsonable

from .base import DONE, IDLE, MISSING, Node


def _size_text(path: str) -> str:
    try:
        if os.path.isdir(path):
            n = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs)
        else:
            n = os.path.getsize(path)
    except OSError:
        return "-"
    return f"{n / 1e6:.1f} MB" if n < 1e9 else f"{n / 1e9:.2f} GB"


class DataNode(Node):
    type_name = "data"

    def __init__(self, path: str = "", reader: str | None = None, **kw):
        super().__init__(**kw)
        self.path = path
        self.reader = reader
        self.data: DataObject | None = None
        self.cached_summary: dict = {}
        self.probe_header: dict = {}
        self.kind: str | None = None          # data type kind from the probe, e.g. "signal"
        self._lock = threading.Lock()
        if path and not self.title:
            self.title = os.path.basename(os.path.normpath(path))
        if path and reader is None:
            spec = find_reader(path)
            self.reader = spec.name if spec else None
            if spec and spec.folder and os.path.isfile(path):
                self.path = os.path.dirname(path)
                self.title = os.path.basename(os.path.normpath(self.path))

    @property
    def loaded(self) -> bool:
        return self.data is not None

    def outputs(self):
        if self.data is not None:
            return {"out": type(self.data)}
        return {"out": DATA_TYPES.get(self.kind or "", DataObject)}

    # metadata -----------------------------------------------------------------
    def probe(self) -> dict:
        """Read metadata only (fast). Falls back to file size when the reader has no probe."""
        if not os.path.exists(self.path):
            self.set_state(MISSING, f"File not found: {self.path}")
            return {}
        spec = READERS.get(self.reader or "")
        info = {}
        if spec is not None and spec.probe is not None:
            try:
                info = spec.probe(self.path) or {}
            except Exception as e:  # a failing probe must not stop placing the block
                info = {"summary": {"probe": f"failed ({type(e).__name__})"}}
        summary = dict(info.get("summary") or {})
        summary.setdefault("format", os.path.splitext(self.path)[1].lstrip(".").lower() or "folder")
        summary["size"] = _size_text(self.path)
        summary["held"] = "on disk (loads when needed)"
        self.cached_summary = summary
        self.probe_header = to_jsonable(info.get("header") or {})
        self.kind = info.get("kind", self.kind)
        if self.graph:
            self.graph.emit("node_changed", node=self)
        return summary

    # samples ------------------------------------------------------------------
    def load(self) -> DataObject:
        with self._lock:
            if self.data is None:
                if not os.path.exists(self.path):
                    self.set_state(MISSING, f"File not found: {self.path}")
                    raise FileNotFoundError(self.path)
                spec = READERS.get(self.reader or "")
                if spec is None:
                    raise ValueError(f"No reader for {self.path}")
                self.data = spec.func(self.path)
                self.kind = self.data.kind
                self.cached_summary = dict(self.data.summary(), size=_size_text(self.path), held="in memory")
                self.set_state(DONE)
        return self.data

    def set_reader(self, name: str) -> list[str]:
        """Read the file with another reader (e.g. a CSV as a table instead of a signal). Its metadata is read
        again and everything below is out of date; links into inputs that cannot take the new data type are
        removed. Returns those links as text."""
        if name == self.reader:
            return []
        with self._lock:
            self.reader = name
            self.data = None
        self.cached_summary, self.probe_header, self.kind = {}, {}, None
        if os.path.exists(self.path):
            self.set_state(IDLE)
            self.probe()
        dropped = []
        g = self.graph
        if g is not None:
            from nims.framework.core.registry import types_compatible
            new = self.outputs()["out"]
            for link in list(g.output_links(self)):
                dst = g.nodes.get(link.dst)
                want = dst.inputs().get(link.dst_port) if dst is not None else None
                if want is not None and new is not DataObject and not types_compatible(new, want):
                    dropped.append(f"{self.title} → {dst.title}.{link.dst_port}")
                    g.disconnect(link)
        self.changed()
        return dropped

    def unload(self):
        with self._lock:
            self.data = None
        self.cached_summary["held"] = "on disk (loads when needed)"
        self.set_state(IDLE)

    def summary(self):
        if self.data is not None:
            return dict(self.data.summary(), held="in memory")
        return dict(self.cached_summary)

    def details(self):
        if self.data is not None:
            d = self.data.details()
        else:
            d = dict(self.cached_summary)
            if self.probe_header:
                d["header"] = self.probe_header
        return {"reader": self.reader, "path": self.path, **d}

    def fingerprint_source(self) -> tuple:
        """Identity of the file contents for caching (path + size + modification time)."""
        try:
            st = os.stat(self.path)
            return (self.path, self.reader, st.st_size, st.st_mtime_ns)
        except OSError:
            # no file (e.g. data set in memory by a script): identity of this block and its data object
            return ("memory", self.id, id(self.data))

    def to_dict(self):
        return dict(super().to_dict(), path=self.path, reader=self.reader, summary=self.cached_summary,
                    kind=self.kind)

    @classmethod
    def from_dict(cls, d):
        n = cls(path=d.get("path", ""), reader=d.get("reader"))
        n._load_common(d)
        n.cached_summary = d.get("summary", {})
        n.kind = d.get("kind")
        if n.path and not os.path.exists(n.path):
            n.state, n.error = MISSING, f"File not found: {n.path}"
        return n
