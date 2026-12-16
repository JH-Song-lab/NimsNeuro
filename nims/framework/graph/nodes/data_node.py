"""Data block: a raw recording (or saved NIMS file) on disk.

Only metadata is read when the block is placed (reader probe). The samples are loaded the
first time a downstream block or viewer actually needs them. A large recording stays in its file even then
(SignalData.data is a FileArray, nims/framework/datatype/lazy.py): blocks read the parts they need.

Several outputs: a reader may return {port: data} instead of one data object (e.g. a Spike2 file whose channels
have different sampling rates: one signal per rate, ports "5000 Hz", "1000 Hz"). Its probe then names them
({"outputs": {port: {"kind": ...}}}), so the ports exist before the samples are loaded; they are saved with the
workspace (links to them survive reopening). `data` is the first output (summaries, views), `port_data` all of
them. One data object = the single port "out", as always.
"""
from __future__ import annotations

import os
import threading

from nims.framework.core.registry import READERS, find_reader
from nims.framework.datatype import DATA_TYPES, DataObject, to_jsonable
from nims.framework.datatype.lazy import close_files, has_lazy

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


def _brief(v) -> str:
    """A few words about one output: "3 ch" for channel data, else its type."""
    n = getattr(v, "n_channels", None)
    return f"{n} ch" if n is not None else getattr(v, "label", type(v).__name__)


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
        self.port_data: dict[str, DataObject] = {}   # every output, when the reader gives several
        self.port_kinds: dict[str, str] = {}         # their ports and kinds (from the probe, saved)
        self._loaded_from: tuple | None = None       # fingerprint_source() of the file when it was read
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
        if self.port_data:
            return {p: type(v) for p, v in self.port_data.items()}
        if self.port_kinds:
            return {p: DATA_TYPES.get(k or "", DataObject) for p, k in self.port_kinds.items()}
        if self.data is not None:
            return {"out": type(self.data)}
        return {"out": DATA_TYPES.get(self.kind or "", DataObject)}

    def values(self) -> dict:
        """{port: loaded data} (load() first)."""
        return dict(self.port_data) if self.port_data else {"out": self.data}

    def held(self):
        """What the block holds in memory (None when nothing): its data, or {port: data}."""
        return dict(self.port_data) if self.port_data else self.data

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
        outs = info.get("outputs") or {}
        self.port_kinds = {str(p): (o or {}).get("kind", self.kind or "signal") for p, o in outs.items()} \
            if len(outs) > 1 else {}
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
                source = self.fingerprint_source()
                value = spec.func(self.path)
                self._loaded_from = source
                if isinstance(value, dict) and len(value) > 1:   # several outputs (e.g. one per sampling rate)
                    self.port_data = {str(p): v for p, v in value.items()}
                    self.port_kinds = {p: v.kind for p, v in self.port_data.items()}
                    self.data = next(iter(self.port_data.values()))
                    summary = {"outputs": " · ".join(f"{p}: {_brief(v)}" for p, v in self.port_data.items())}
                else:
                    if isinstance(value, dict):
                        value = next(iter(value.values()))
                    self.port_data, self.port_kinds = {}, {}
                    self.data = value
                    summary = self.data.summary()
                self.kind = self.data.kind
                self.cached_summary = dict(summary, size=_size_text(self.path), held=self._held_text())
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
            self.port_data = {}
        if self.path:
            close_files(self.path)
        self.cached_summary, self.probe_header, self.kind, self.port_kinds = {}, {}, None, {}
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

    def file_changed(self) -> bool:
        """The samples held were read from the file before it changed on disk (size or modification time)."""
        return (self.data is not None and self._loaded_from is not None and os.path.exists(self.path)
                and self.fingerprint_source() != self._loaded_from)

    def unload(self):
        with self._lock:
            self.data = None
            self.port_data = {}
            self._loaded_from = None
        if self.path:
            close_files(self.path)   # a recording left in its file kept it open
        self.cached_summary["held"] = "on disk (loads when needed)"
        self.set_state(IDLE)

    def summary(self):
        if self.port_data:
            return dict(self.cached_summary)
        if self.data is not None:
            return dict(self.data.summary(), held=self._held_text())
        return dict(self.cached_summary)

    def _held_text(self) -> str:
        return "in the file (parts read when needed)" if has_lazy(self.held()) else "in memory"

    def details(self):
        if self.port_data:
            d = {p: v.details() for p, v in self.port_data.items()}
        elif self.data is not None:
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
        out = dict(super().to_dict(), path=self.path, reader=self.reader, summary=self.cached_summary,
                   kind=self.kind)
        if self.port_kinds:
            out["ports"] = dict(self.port_kinds)
        return out

    @classmethod
    def from_dict(cls, d):
        n = cls(path=d.get("path", ""), reader=d.get("reader"))
        n._load_common(d)
        n.cached_summary = d.get("summary", {})
        n.kind = d.get("kind")
        n.port_kinds = dict(d.get("ports") or {})
        if n.path and not os.path.exists(n.path):
            n.state, n.error = MISSING, f"File not found: {n.path}"
        return n
