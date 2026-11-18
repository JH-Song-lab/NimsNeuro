"""For-each-file loop frame (a Scratch-like C block): the blocks inside run once per recording.

Blocks
  ForEachNode      the frame. Holds an inner Graph (like a group) and the file list: a glob
                   pattern ("D:/rec/*.rhs", "**" searches sub-folders) or files picked one by one.
                   Outputs: one stacked table per Loop output (a "file" column first) and "status"
                   (one row per file: file, status, error, seconds, saved (the files its Save blocks wrote,
                   "; "-separated), path).
  CurrentFileNode  "Current file", the source inside the frame (one per frame). While editing it is
                   the frame's preview file, so block windows / views / Live mode inside the frame work
                   exactly like with a normal data block; during a loop run it is each file in turn.
  LoopOutputNode   "Loop output", inside the frame. A table connected here leaves the frame: the
                   tables of every file are stacked into one. Only tables can leave a loop; other
                   results are written per file by Save blocks inside the frame.

Save blocks inside a frame write one file per recording. The Save dialog builds the name from choices (results
folder / next to each recording / another folder, the recording's name + an ending; nims/framework/graph/per_file_names.py);
it is stored as a path template with placeholders, filled per recording:
  {name} file name without extension   {folder} folder of the recording   {index} 1, 2, 3 ...
  {file} file name with extension      {ext} extension without the dot
A relative template (e.g. "{name}_filt.nwb") is written next to the recording.

The loop itself runs in worker processes (nims/framework/graph/foreach_run.py); model operations such as
wrapping a selection or moving blocks in / out of a frame are in nims/framework/graph/foreach.py.
"""
from __future__ import annotations

import glob
import math
import os
import string
from typing import TYPE_CHECKING

from nims.framework.core.registry import find_reader
from nims.framework.datatype import DataObject, TableData

from .base import DONE, ERROR, IDLE, STALE, Node
from .data_node import DataNode

if TYPE_CHECKING:
    from ..graph import Graph

PLACEHOLDERS = ("name", "folder", "index", "file", "ext")
STATUS_PORT = "status"
STATUS_COLUMNS = ["file", "status", "error", "seconds", "saved", "path"]   # saved: files its Save blocks wrote


# files ------------------------------------------------------------------------------------------
def reader_for(path: str) -> str | None:
    """Reader name for a recording file or a folder recording (e.g. a TDT block)."""
    if os.path.isdir(path):
        try:
            names = sorted(os.listdir(path))
        except OSError:
            return None
        for fn in names:
            spec = find_reader(fn)
            if spec is not None and spec.folder:
                return spec.name
        return None
    spec = find_reader(path)
    return spec.name if spec else None


def expand_pattern(pattern: str) -> list[str]:
    """Recordings matching a glob pattern (sorted, readable formats only, folder readers -> folder)."""
    if not pattern:
        return []
    out, seen = [], set()
    for p in sorted(glob.glob(os.path.expanduser(pattern), recursive=True)):
        p = os.path.normpath(p)
        if os.path.isfile(p):
            spec = find_reader(p)
            if spec is None:
                continue
            if spec.folder:
                p = os.path.dirname(p)
        elif reader_for(p) is None:
            continue
        key = os.path.normcase(p)
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def display_names(paths: list[str]) -> list[str]:
    """Short unique names: the file name without extension (a sub-folder path if names repeat)."""
    stems = [os.path.splitext(os.path.basename(os.path.normpath(p)))[0] for p in paths]
    if len(set(stems)) == len(stems):
        return stems
    try:
        common = os.path.commonpath([os.path.dirname(os.path.normpath(p)) for p in paths])
    except ValueError:  # different drives
        common = ""
    out = []
    for p in paths:
        rel = os.path.relpath(os.path.normpath(p), common) if common else p
        out.append(os.path.splitext(rel)[0].replace("\\", "/"))
    return out


def loop_vars(path: str, index: int) -> dict:
    """Placeholder values of one recording (index starts at 1)."""
    p = os.path.normpath(path)
    base = os.path.basename(p)
    stem, ext = os.path.splitext(base)
    return {"name": stem, "folder": os.path.dirname(os.path.abspath(p)), "index": index, "file": base,
            "ext": ext.lstrip(".")}


def template_fields(template: str) -> set[str]:
    try:
        return {f for _, f, _, _ in string.Formatter().parse(template) if f}
    except ValueError:
        return set()


def has_placeholder(template: str) -> bool:
    return bool({f.split(":")[0].split("!")[0] for f in template_fields(template)} & set(PLACEHOLDERS))


def resolve_template(template: str, vars: dict) -> str:
    """Fill {name} / {folder} / {index} / {file} / {ext}; a relative result goes next to the recording."""
    try:
        path = template.format_map(vars)
    except (KeyError, IndexError) as e:
        raise ValueError(f"Unknown placeholder {{{e.args[0]}}} in '{template}'. "
                         f"Use {', '.join('{' + p + '}' for p in PLACEHOLDERS)}.") from None
    except ValueError as e:
        raise ValueError(f"Invalid file name template '{template}': {e}") from None
    if not os.path.isabs(path):
        path = os.path.join(vars["folder"], path)
    return os.path.normpath(path)


def status_table(rows: list[dict]) -> TableData:
    return TableData.from_records([{c: r.get(c, "") for c in STATUS_COLUMNS} for r in rows],
                                  columns=STATUS_COLUMNS, source={"name": "For each file: status"})


def stack_tables(tables: list[TableData], names: list[str], name: str = "") -> TableData:
    """Stack per-file tables with a first column "file" ("loop_file" if a table already has "file")."""
    key = "file" if not any("file" in t.columns for t in tables) else "loop_file"
    out = TableData.concat(tables, key=key, keys=names, source={"name": name or "For each file"})
    if not tables:
        out = TableData.from_records([], columns=[key], source={"name": name or "For each file"})
    return out


# blocks -----------------------------------------------------------------------------------------
class CurrentFileNode(DataNode):
    """The recording of the current iteration (the preview file while editing)."""

    type_name = "foreach_file"

    def __init__(self, **kw):
        self._override = ""
        super().__init__(path="", reader=None, **kw)
        self.title = self.title or "Current file"

    @property
    def frame(self) -> "ForEachNode | None":
        p = self.graph.parent if self.graph is not None else None
        return p if isinstance(p, ForEachNode) else None

    # the path follows the frame's preview file; a worker process sets it per file
    @property
    def path(self) -> str:
        if self._override:
            return self._override
        f = self.frame
        return f.preview if f is not None else ""

    @path.setter
    def path(self, value):
        self._override = value or ""

    @property
    def reader(self) -> str | None:
        p = self.path
        return reader_for(p) if p else None

    @reader.setter
    def reader(self, value):
        pass  # always derived from the path

    def probe(self) -> dict:
        if not self.path:
            self.cached_summary = {}
            return {}
        return super().probe()

    def load(self) -> DataObject:
        if not self.path:
            raise ValueError("The For-each frame has no files yet: choose a folder or files in its header.")
        return super().load()

    def summary(self):
        s = super().summary()
        p = self.path
        out = {"file": os.path.basename(os.path.normpath(p)) if p else "(no files)"}
        out.update({k: v for k, v in s.items() if k != "held"})
        return out

    def to_dict(self):
        return dict(Node.to_dict(self), summary=self.cached_summary, kind=self.kind)

    @classmethod
    def from_dict(cls, d):
        n = cls()
        n._load_common(d)
        n.cached_summary = d.get("summary", {}) or {}
        n.kind = d.get("kind")
        return n


class LoopOutputNode(Node):
    """A table connected here leaves the frame (stacked over all files) through the port `name`."""

    type_name = "foreach_output"
    type_hint = ("Only tables can leave a For-each loop (e.g. from Measure or Statistics blocks). "
                 "Write other results per file with a Save block inside the frame.")

    def __init__(self, name: str = "table", **kw):
        super().__init__(**kw)
        self.name = name
        self.title = self.title or name

    def inputs(self):
        return {"in": TableData}

    def to_dict(self):
        return dict(super().to_dict(), name=self.name)

    @classmethod
    def from_dict(cls, d):
        n = cls(name=d.get("name", "table"))
        n._load_common(d)
        return n


class ForEachNode(Node):
    """The loop frame: file list + inner pipeline; outputs stacked tables and a per-file status table."""

    type_name = "foreach"
    PATTERN, FILES = "pattern", "files"
    DEFAULT_SIZE = (760.0, 340.0)
    MIN_SIZE = (580.0, 200.0)

    def __init__(self, inner: "Graph | None" = None, mode: str = "pattern", pattern: str = "",
                 files: list | None = None, workers: int = 0, preview: str = "", size=DEFAULT_SIZE, **kw):
        super().__init__(**kw)
        self.title = self.title or "For each file"
        if inner is None:
            from ..graph import Graph
            inner = Graph()
        self.inner = inner
        self.inner.parent = self
        self.mode = mode if mode in (self.PATTERN, self.FILES) else self.PATTERN
        self.pattern = pattern or ""
        self.files = [str(f) for f in (files or [])]
        self.workers = int(workers or 0)
        self.preview = preview or ""
        self.size = (max(self.MIN_SIZE[0], float(size[0])), max(self.MIN_SIZE[1], float(size[1])))
        # run state (not saved)
        self.result: dict | None = None
        self.result_fp: str | None = None
        self.file_status: list[dict] = []
        self.progress = (0, 0)
        self.running = False

    @classmethod
    def new(cls, pos=(0.0, 0.0), size=DEFAULT_SIZE, **kw) -> "ForEachNode":
        """A frame with its Current file block (left) and one Loop output (right)."""
        f = cls(pos=pos, size=size, **kw)
        x, y = f.pos
        f.inner.add_node(CurrentFileNode(pos=(x + 40, y + 120)))
        f.inner.add_node(LoopOutputNode(name="table", pos=(x + f.size[0] - 130, y + 120)))
        return f

    # members ------------------------------------------------------------------------------
    def current_node(self) -> CurrentFileNode | None:
        return next((n for n in self.inner.nodes.values() if isinstance(n, CurrentFileNode)), None)

    def output_nodes(self) -> list[LoopOutputNode]:
        return sorted((n for n in self.inner.nodes.values() if isinstance(n, LoopOutputNode)),
                      key=lambda n: (n.pos[1], n.pos[0]))

    def inputs(self):
        return {}

    def outputs(self):
        out = {o.name: TableData for o in self.output_nodes()}
        out[STATUS_PORT] = TableData
        return out

    def free_output_name(self, base: str = "table") -> str:
        taken = {o.name for o in self.output_nodes()} | {STATUS_PORT}
        if base not in taken:
            return base
        k = 2
        while f"{base}{k}" in taken:
            k += 1
        return f"{base}{k}"

    def move_by(self, dx: float, dy: float):
        """Move the frame and every block inside it (positions are canvas coordinates)."""
        self.pos = (self.pos[0] + dx, self.pos[1] + dy)
        for n in self.inner.nodes.values():
            n.pos = (n.pos[0] + dx, n.pos[1] + dy)
        for note in self.inner.notes.values():
            note.pos = (note.pos[0] + dx, note.pos[1] + dy)

    def move_to(self, pos):
        self.move_by(pos[0] - self.pos[0], pos[1] - self.pos[1])

    def rect(self) -> tuple[float, float, float, float]:
        return (self.pos[0], self.pos[1], self.size[0], self.size[1])

    # files ----------------------------------------------------------------------------------
    def resolved_files(self) -> list[str]:
        """The recordings to process. A pattern never picks up files that the frame's own Save blocks
        write (e.g. "*.npz" with a Save block "{name}_filt.npz" next to the recordings)."""
        if self.mode == self.FILES:
            return [os.path.normpath(f) for f in self.files if f]
        files = expand_pattern(self.pattern)
        templates = [n.path for n in self.inner.iter_all()
                     if getattr(n, "mode", None) == "save" and isinstance(getattr(n, "path", None), str)
                     and has_placeholder(n.path)]
        if not templates or not files:
            return files
        produced = set()
        for i, f in enumerate(files):
            v = loop_vars(f, i + 1)
            for t in templates:
                try:
                    produced.add(os.path.normcase(resolve_template(t, v)))
                except ValueError:
                    pass
        return [f for f in files if os.path.normcase(f) not in produced]

    def listed_files(self, max_age: float = 2.0) -> list[str]:
        """resolved_files() remembered for `max_age` seconds (for display: the canvas repaints often)."""
        import time
        key = (self.mode, self.pattern, tuple(self.files))
        c = getattr(self, "_listed", None)
        now = time.monotonic()
        if c is None or c[0] != key or now - c[1] > max_age:
            c = (key, now, self.resolved_files())
            self._listed = c
        return list(c[2])

    def files_signature(self) -> list:
        sig = []
        for p in self.resolved_files():
            try:
                st = os.stat(p)
                sig.append((p, st.st_size, st.st_mtime_ns))
            except OSError:
                sig.append((p, None, None))
        return sig

    def source_text(self) -> str:
        if self.mode == self.FILES:
            n = len(self.files)
            if n == 0:
                return "(no files — choose a folder or files)"
            first = os.path.basename(self.files[0])
            return f"{n} file{'s' if n != 1 else ''}: {first}{', …' if n > 1 else ''}"
        return self.pattern or "(no files — choose a folder or files)"

    @property
    def n_workers(self) -> int:
        """Worker processes to use (0 = automatic: number of CPU cores − 1)."""
        if self.workers > 0:
            return self.workers
        return max(1, (os.cpu_count() or 2) - 1)

    def _fix_preview(self, files: list[str] | None = None):
        files = self.resolved_files() if files is None else files
        keys = {os.path.normcase(os.path.normpath(f)) for f in files}
        if not self.preview or os.path.normcase(os.path.normpath(self.preview)) not in keys:
            self.preview = files[0] if files else ""

    def _preview_changed(self):
        cur = self.current_node()
        if cur is not None:
            cur.data = None
            cur.cached_summary = {}
            cur.kind = None
            if cur.state not in (IDLE,):
                cur.state, cur.error = IDLE, ""
            if cur.path and os.path.exists(cur.path):
                try:
                    cur.probe()
                except Exception:  # metadata is optional
                    pass

    def set_source(self, mode: str | None = None, pattern: str | None = None, files: list | None = None):
        """Change the file list (pattern or explicit files). The preview stays if it is still listed."""
        old = (self.mode, self.pattern, list(self.files), self.preview)
        if mode is not None:
            self.mode = mode if mode in (self.PATTERN, self.FILES) else self.PATTERN
        if pattern is not None:
            self.pattern = str(pattern)
        if files is not None:
            self.files = [os.path.normpath(str(f)) for f in files]
        self._fix_preview()
        if (self.mode, self.pattern, self.files, self.preview) != old:
            if old[3] != self.preview:
                self._preview_changed()
            self.changed()

    def set_preview(self, path: str):
        path = os.path.normpath(path) if path else ""
        if path == (os.path.normpath(self.preview) if self.preview else ""):
            return
        self.preview = path
        self._preview_changed()
        # the loop result does not depend on the preview file: only the blocks inside see a new file
        cur = self.current_node()
        if cur is not None:
            self.inner.invalidate_from(cur, propagate_up=False)
        if self.graph is not None:
            self.graph.emit("node_changed", node=self)

    def set_workers(self, n: int):
        n = max(0, int(n))
        if n != self.workers:
            self.workers = n
            if self.graph is not None:  # does not change any result
                self.graph.emit("node_changed", node=self)

    def set_size(self, w: float, h: float):
        size = (max(self.MIN_SIZE[0], float(w)), max(self.MIN_SIZE[1], float(h)))
        if size != tuple(self.size):
            self.size = size
            if self.graph is not None:
                self.graph.emit("node_changed", node=self)

    # state ----------------------------------------------------------------------------------
    def changed(self):
        """Settings changed (file list / preview): blocks inside see a new current file."""
        cur = self.current_node()
        if cur is not None:
            self.inner.invalidate_from(cur, propagate_up=False)
        if self.graph is not None:
            self.graph.emit("node_changed", node=self)
            self.graph.invalidate_from(self)

    def invalidate(self):
        if self.result is not None or self.state in (DONE, ERROR):
            self.set_state(STALE if self.result is not None else IDLE)

    def set_progress(self, statuses: list[dict], total: int):
        """Called by the loop runner (possibly from a worker thread)."""
        self.file_status = [dict(s) for s in statuses]
        done = sum(1 for s in statuses if s.get("status") in ("done", "error"))
        self.progress = (done, total)
        if self.graph is not None:
            self.graph.emit("foreach_progress", node=self)

    def store(self, outputs: dict, fp: str | None, statuses: list[dict]):
        self.result = dict(outputs)
        self.result_fp = fp
        self.file_status = [dict(s) for s in statuses]
        failed = [s for s in statuses if s.get("status") == "error"]
        self.warnings = ([f"{len(failed)} of {len(statuses)} files failed — see the '{STATUS_PORT}' output"]
                         if failed else [])
        self.set_state(DONE)

    def clear(self):
        self.result = None
        self.result_fp = None
        self.set_state(IDLE)

    def status_counts(self) -> dict:
        c = {"done": 0, "error": 0, "running": 0, "waiting": 0, "cancelled": 0}
        for s in self.file_status:
            c[s.get("status", "waiting")] = c.get(s.get("status", "waiting"), 0) + 1
        return c

    # display ----------------------------------------------------------------------------------
    def summary(self):
        files = self.resolved_files()
        out = {"files": len(files), "preview": os.path.basename(self.preview) if self.preview else "-",
               "cores": self.n_workers}
        if self.file_status:
            c = self.status_counts()
            out["done"] = f"{c['done']}/{len(self.file_status)}" + (f", {c['error']} failed" if c["error"] else "")
        return out

    def details(self):
        d = dict(self.summary(), source=self.source_text())
        if self.file_status:
            d["status"] = [f"{s.get('file')}: {s.get('status')}"
                           + (f" — {s.get('error')}" if s.get("error") else "")
                           + (f" ({s.get('seconds'):.1f} s)" if isinstance(s.get("seconds"), (int, float))
                              and not math.isnan(s.get("seconds")) else "")
                           for s in self.file_status]
        return d

    # serialization ----------------------------------------------------------------------------
    def to_dict(self):
        return dict(super().to_dict(), inner=self.inner.to_dict(), mode=self.mode, pattern=self.pattern,
                    files=list(self.files), workers=self.workers, preview=self.preview, size=list(self.size))

    @classmethod
    def from_dict(cls, d):
        from ..graph import Graph
        n = cls(inner=Graph.from_dict(d.get("inner", {})), mode=d.get("mode", cls.PATTERN),
                pattern=d.get("pattern", ""), files=d.get("files") or [], workers=d.get("workers", 0),
                preview=d.get("preview", ""), size=d.get("size") or cls.DEFAULT_SIZE)
        n._load_common(d)
        return n


def enclosing_frame(node: Node) -> ForEachNode | None:
    """The For-each frame whose inner graph holds `node` directly (None otherwise)."""
    g = node.graph
    p = g.parent if g is not None else None
    return p if isinstance(p, ForEachNode) else None


def inside_loop(node: Node) -> ForEachNode | None:
    """The For-each frame that contains `node`, directly or inside groups."""
    g = node.graph
    for _ in range(64):
        if g is None or g.parent is None:
            return None
        if isinstance(g.parent, ForEachNode):
            return g.parent
        g = g.parent.graph
    return None


__all__ = ["ForEachNode", "CurrentFileNode", "LoopOutputNode", "STATUS_PORT", "PLACEHOLDERS", "display_names",
           "enclosing_frame", "expand_pattern", "has_placeholder", "inside_loop", "loop_vars", "reader_for",
           "resolve_template", "stack_tables", "status_table"]
