"""File writers (format conversion), one format per file. Every module here is imported at startup.

Adding a format = one new file in this folder with one decorated function:

    @writer("NWB", extension="nwb", data_types=(SignalData, SpikeData),
            description="Neurodata Without Borders", options={"compression": None})
    def write_nwb(obj, path: str, **options): ...

The function receives a data object the spec accepts (checked before the call, with a clear
error otherwise) and a path that already ends with the format's extension. `options` lists the
keyword options and their defaults (the Save block uses the defaults; `convert()` passes them).

    write(obj, "out/rec.nwb")             # format from the extension
    write(obj, "out/rec", format="NWB")   # extension added from the format

A signal still in its file (LazyArray, large recordings) is read whole before the writer gets it (memory checked),
unless the writer says it writes in pieces (streams=True): it then gets the LazyArray and reads part by part
(x.data[rows, a:b], x.data.blocks()), and the file must be the same as written from the whole signal.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable

from nims.framework.core import user_modules
from nims.framework.datatype import DataObject
from nims.framework.datatype.lazy import close_files, materialize


@dataclass
class WriterSpec:
    name: str
    func: Callable                 # func(obj, path, **options) -> None
    extension: str                 # lowercase, without dot
    data_types: tuple = (DataObject,)
    description: str = ""
    options: dict = field(default_factory=dict)
    streams: bool = False          # writes a LazyArray part by part (module docstring)

    def accepts(self, obj_or_type) -> bool:
        t = obj_or_type if isinstance(obj_or_type, type) else type(obj_or_type)
        return issubclass(t, tuple(self.data_types))

    def type_labels(self) -> str:
        return ", ".join(getattr(t, "label", t.__name__) for t in self.data_types)

    def check(self, obj):
        if not self.accepts(obj):
            label = getattr(obj, "label", type(obj).__name__)
            raise TypeError(f"{self.name} cannot store {label} data (it accepts: {self.type_labels()}). "
                            f"Choose another format, e.g. NIMS .npz.")

    def with_extension(self, path: str) -> str:
        """`path` with this format's extension (a known format extension is replaced, else appended)."""
        root, ext = os.path.splitext(path)
        ext = ext.lower().lstrip(".")
        if ext == self.extension:
            return path
        if ext in known_extensions():
            return f"{root}.{self.extension}"
        return f"{path}.{self.extension}"

    def file_filter(self) -> str:
        return f"{self.description or self.name} (*.{self.extension})"

    def write(self, obj, path: str, **options) -> str:
        """Check the type, fix the extension, create the folder and write. Returns the final path."""
        self.check(obj)
        unknown = set(options) - set(self.options)
        if unknown:
            raise TypeError(f"{self.name}: unknown option(s) {sorted(unknown)}; valid: {sorted(self.options)}")
        path = self.with_extension(path)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if not self.streams:
            obj = materialize(obj)     # samples still in a file are read first (memory checked): writers get arrays
        close_files(path)          # a file open for reading cannot be written over (Windows)
        self.func(obj, path, **{**self.options, **options})
        return path


WRITERS: dict[str, WriterSpec] = {}
user_modules.track("writer", WRITERS)   # module files outside nims/modules may add writers


def writer(name: str, *, extension: str, data_types: tuple = (DataObject,), description: str = "",
           options: dict | None = None, streams: bool = False):
    def deco(func):
        WRITERS[name] = WriterSpec(name=name, func=func, extension=extension.lower().lstrip("."),
                                   data_types=tuple(data_types), description=description,
                                   options=dict(options or {}), streams=streams)
        return func
    return deco


_loaded = False


def load_writers():
    """Import every writer module (load_plugins does it at startup; cheap to call again)."""
    global _loaded
    if not _loaded:
        _loaded = True
        from nims.framework.core.registry import load_plugins
        load_plugins()


def known_extensions() -> set[str]:
    load_writers()
    return {s.extension for s in WRITERS.values()}


def find_writer(name_or_path: str) -> WriterSpec | None:
    """Writer by name (e.g. "NWB"), else by the extension of a path (e.g. "x/rec.nwb")."""
    load_writers()
    if name_or_path in WRITERS:
        return WRITERS[name_or_path]
    ext = os.path.splitext(name_or_path)[1].lower().lstrip(".")
    return next((s for s in WRITERS.values() if ext and s.extension == ext), None)


def write(obj: DataObject, path: str, format: str | None = None, **options) -> str:
    """Write `obj` with the writer named `format` (or chosen by the extension of `path`)."""
    spec = find_writer(format or path)
    if spec is None:
        raise ValueError(f"No writer for {format or path!r}. Known formats: {', '.join(WRITERS)}")
    return spec.write(obj, path, **options)
