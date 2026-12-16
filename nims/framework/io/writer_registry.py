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

Saving is all or nothing: the writer gets a path in a staging folder (".nims-saving-…") next to the target, and only
when it returns are its files (the main file and any it writes beside it: .json, .events.csv …) moved into place; an
error, Stop or a crash half way leaves the files saved before untouched and nothing half written. A writer that
needs the final name uses final_path(path); one that removes an old file beside the target registers it with
after_saved(fn) (run once the new files are in place).
"""
from __future__ import annotations

import contextvars
import os
import shutil
import tempfile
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
        path = self.with_extension(os.path.normpath(path))   # "…/out/" is "…/out" (a trailing separator: no name)
        folder = os.path.dirname(os.path.abspath(path))
        os.makedirs(folder, exist_ok=True)
        if not self.streams:
            obj = materialize(obj)     # samples still in a file are read first (memory checked): writers get arrays
        # written in a folder of its own next to the target, then moved in: a write that stops half way (an error,
        # Stop, a crash) never leaves a half-written file under the result's name (module docstring)
        _drop_old_staging(folder)
        staging = tempfile.mkdtemp(prefix=STAGING_PREFIX, dir=folder)
        cleanups: list = []
        token = _saving.set((staging, folder, cleanups))
        try:
            self.func(obj, os.path.join(staging, os.path.basename(path)), **{**self.options, **options})
            for name in os.listdir(staging):
                target = os.path.join(folder, name)
                close_files(target)          # a file open for reading cannot be written over (Windows)
                if os.path.isdir(target) and not os.path.islink(target):
                    shutil.rmtree(target)
                os.replace(os.path.join(staging, name), target)
            for fn in cleanups:
                fn()
        finally:
            _saving.reset(token)
            shutil.rmtree(staging, ignore_errors=True)
        return path


_saving: contextvars.ContextVar = contextvars.ContextVar("nims_saving", default=None)
STAGING_PREFIX = ".nims-saving-"
STALE_STAGING_S = 3600   # a staging folder this old was left by a save that was ended (process killed)


def _drop_old_staging(folder: str):
    import time
    try:
        names = [n for n in os.listdir(folder) if n.startswith(STAGING_PREFIX)]
    except OSError:
        return
    for name in names:
        full = os.path.join(folder, name)
        try:
            if time.time() - os.path.getmtime(full) > STALE_STAGING_S:
                shutil.rmtree(full, ignore_errors=True)
        except OSError:
            pass


def final_path(path: str) -> str:
    """Where a file a writer is writing now ends up (writers write in a staging folder first)."""
    now = _saving.get()
    if now is None:
        return path
    staging, folder, _ = now
    full = os.path.abspath(path)
    return os.path.join(folder, os.path.relpath(full, staging)) if full.startswith(os.path.abspath(staging)) else path


def after_saved(fn: Callable[[], None]):
    """Run `fn` once the files are in place (e.g. remove a stale sidecar of the final file); at once when not
    saving through a writer."""
    now = _saving.get()
    if now is None:
        fn()
    else:
        now[2].append(fn)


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
