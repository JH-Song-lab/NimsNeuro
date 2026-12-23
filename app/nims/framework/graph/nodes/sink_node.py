"""Result block: RAM (keep in memory) or Save (also write a file in a chosen format).

Inside a For-each frame the path is a template: "{folder}/{name}_filt.nwb" writes one file per
recording (placeholders in nims/framework/graph/nodes/foreach_node.py).

The Save block is also the format converter: Data block -> Save(format="NWB") writes the
recording as NWB. Formats come from the writer registry (nims/framework/io/writer_registry); the file is read back
through the reader registry, so a saved block can feed the next pipeline in any format.

A block that holds a result is a checkpoint: the blocks below start from it and nothing above it
runs (nims/framework/graph/engine.py). A Save block whose input is removed keeps passing on its file.

RAM with "Keep on disk" (`disk`, chosen by the user): the result is written to the cache folder and held as
memory maps of those files, so it takes almost no memory (nims/framework/graph/disk_cache.py). Its files are
deleted when the result is replaced or cleared and when the block is deleted (deleted()).
"""
from __future__ import annotations

import os

from nims.framework.datatype import DataObject
from nims.framework.datatype.base import DATA_TYPES

from .. import disk_cache
from .base import DONE, ERROR, IDLE, MISSING, STALE, Node
from .foreach_node import has_placeholder

DEFAULT_FORMAT = "NIMS .npz"


class SinkNode(Node):
    """RAM: keep the result in memory. SAVE: also write it to `path` with the writer `format`."""

    type_name = "sink"
    RAM, SAVE = "ram", "save"

    def __init__(self, mode: str = "ram", path: str = "", format: str = DEFAULT_FORMAT, **kw):
        super().__init__(**kw)
        self.result_fp: str | None = None   # fingerprint of the pipeline that produced `result`/the file
        self._mode, self._path, self._format = mode, path, format or DEFAULT_FORMAT
        self.result: DataObject | None = None
        self.cached_summary: dict = {}
        self.kind = ""  # data kind of the last result (output type while nothing is connected)
        self.disk = False                  # RAM: keep the result on disk (cache folder) instead of in memory
        self.disk_dir: str | None = None   # folder of the result kept on disk now
        if not self.title:
            self.title = "RAM" if mode == self.RAM else (os.path.basename(path) or "Save")

    def inputs(self):
        return {"in": DataObject}

    def outputs(self):
        t = type(self.result) if self.result is not None else None
        if t is None and self.graph:
            t = self.graph.upstream_type(self, "in")
        return {"out": t or DATA_TYPES.get(self.kind) or DataObject}

    # changing where/how the file is written means the next run must write it again
    def _set_output(self, attr: str, value):
        if getattr(self, attr) != value:
            self.result_fp = None
        setattr(self, attr, value)

    mode = property(lambda self: self._mode, lambda self, v: self._set_output("_mode", v))
    path = property(lambda self: self._path, lambda self, v: self._set_output("_path", v))
    format = property(lambda self: self._format, lambda self, v: self._set_output("_format", v or DEFAULT_FORMAT))

    @property
    def has_file(self) -> bool:
        return self.mode == self.SAVE and bool(self.path) and os.path.exists(self.path)

    def writer_spec(self):
        from nims.framework.io.writer_registry import find_writer
        spec = find_writer(self.format)
        if spec is None:
            raise ValueError(f"Unknown save format {self.format!r}.")
        return spec

    def invalidate(self):
        self.out_types = None          # the type it held is no longer known (see Node.invalidate)
        if self.result is not None or self.has_file or self.state in (DONE, ERROR):
            self.set_state(STALE)

    def store(self, result: DataObject, fp: str | None = None, path: str | None = None) -> str:
        """Keep `result` (and write it in Save mode). `path` overrides the file to write without
        changing the block's own path (a For-each frame fills the block's {name} template per file).
        Returns the written path ("" in RAM mode)."""
        written = ""
        if self.mode == self.SAVE:
            if not (path or self.path):
                raise ValueError("Save block has no file path.")
            spec = self.writer_spec()
            spec.check(result)  # clear error before anything changes
            if path:
                written = spec.write(result, path)
            else:
                self.path = written = spec.write(result, self.path)
        old_dir = self.disk_dir
        if self.mode == self.RAM and self.disk:
            folder = disk_cache.new_folder(self.id)
            try:
                result = disk_cache.write(result, folder)
            except Exception:
                disk_cache.remove(folder)
                raise
            self.disk_dir = folder
        else:
            self.disk_dir = None
        self.result = result
        if old_dir:
            disk_cache.remove(old_dir)   # the result it held is replaced
        self.result_fp = fp
        self.cached_summary = result.summary()
        self.kind = result.kind
        self.set_state(DONE)
        return written

    def load_saved(self) -> DataObject:
        from nims.framework.core.registry import find_reader, load_plugins
        load_plugins()
        spec = find_reader(self.path)
        if spec is None:
            if not self.path.lower().endswith(".npz"):
                raise ValueError(f"No reader for {self.path}")
            self.result = DataObject.load(self.path)
        else:
            self.result = spec.func(self.path)
        self.cached_summary = self.result.summary()
        self.kind = self.result.kind
        return self.result

    def clear(self):
        self.result = None
        self.out_types = None
        self._drop_disk()
        self.set_state(STALE if self.has_file else IDLE)

    def _drop_disk(self):
        if self.disk_dir:
            folder, self.disk_dir = self.disk_dir, None
            disk_cache.remove(folder)

    def set_disk(self, on: bool):
        """Turn Keep on disk on / off. On: a result held in memory now moves to disk at once. Off: a result kept on
        disk is dropped (the next run keeps it in memory)."""
        on = bool(on)
        if on == self.disk:
            return
        self.disk = on
        if on and self.result is not None and self.mode == self.RAM:
            folder = disk_cache.new_folder(self.id)
            try:
                self.result = disk_cache.write(self.result, folder)
            except Exception:
                disk_cache.remove(folder)
                raise
            self.disk_dir = folder
        elif not on and self.disk_dir:
            self.clear()

    def deleted(self):
        """The block was deleted: its files on disk go (its result too, so undo brings it back empty)."""
        if self.disk_dir:
            self.clear()

    @property
    def disk_bytes(self) -> int:
        return disk_cache.folder_bytes(self.disk_dir)

    def summary(self):
        s = self.result.summary() if self.result is not None else dict(self.cached_summary)
        if self.result is None and s:
            s["held"] = "on disk" if self.has_file else "not in memory"
        elif self.disk_dir:
            s["held"] = "on disk (cache, deleted when the app closes)"
        return s

    def details(self):
        d = self.result.details() if self.result is not None else self.summary()
        extra = {"file format": self.format} if self.mode == self.SAVE else {}
        return {"mode": self.mode, "path": self.path or "-", **extra, **d}

    def to_dict(self):
        return dict(super().to_dict(), mode=self.mode, path=self.path, format=self.format,
                    summary=self.cached_summary, kind=self.kind, saved=self.mode == self.SAVE and self.state == DONE,
                    result_fp=self.result_fp if self.mode == self.SAVE else None, disk=self.disk)

    @classmethod
    def from_dict(cls, d):
        n = cls(mode=d.get("mode", "ram"), path=d.get("path", ""), format=d.get("format") or DEFAULT_FORMAT)
        n._load_common(d)
        n.cached_summary = d.get("summary", {})
        n.kind = d.get("kind", "")
        n.result_fp = d.get("result_fp")
        n.disk = bool(d.get("disk", False))
        if n.mode == cls.SAVE and n.path and not has_placeholder(n.path):  # templates: one file per loop file
            if not os.path.exists(n.path):
                n.state, n.error = MISSING, "Output file missing; run again to regenerate."
            elif d.get("saved"):
                n.state = DONE
            else:
                n.state = STALE
        return n
