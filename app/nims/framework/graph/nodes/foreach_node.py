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

Parameter sweep (optional): the frame also repeats for each combination of the values of one or more parameters
of blocks inside it (frame.sweep = [{"node": block id, "param": parameter name, "values": [...]}, …], one entry per
parameter: a grid). The runs are files × combinations; the stacked tables and the status table get one column per
parameter, "<block>: <parameter label>", after "file". While editing, the blocks keep their own values (Live and
windows show those); only a run sweeps. Without files (mode "none") the runs are the combinations alone (a Signal
generator inside makes the data): the first column is "run" (run1, run2 …) instead of "file".

Save blocks inside a frame write one file per recording. The Save dialog builds the name from choices (results
folder / next to each recording / another folder, the recording's name + an ending; nims/framework/graph/per_file_names.py);
it is stored as a path template with placeholders, filled per recording:
  {name} file name without extension   {folder} folder of the recording   {index} 1, 2, 3 ...
  {file} file name with extension      {ext} extension without the dot
  {value} the swept values (with a sweep; joined by "_"; a name without it gets "_{value}" before its extension,
          so the runs do not overwrite each other); {value1}, {value2} … one parameter's value
A relative template (e.g. "{name}_filt.nwb") is written next to the recording.

The loop itself runs in worker processes (nims/framework/graph/foreach_run.py); model operations such as
wrapping a selection or moving blocks in / out of a frame are in nims/framework/graph/foreach.py.
"""
from __future__ import annotations

import dataclasses
import glob
import itertools
import math
import os
import re
import string
from typing import TYPE_CHECKING

from nims.framework.core.registry import find_reader
from nims.framework.datatype import DataObject, TableData

from .base import DONE, ERROR, IDLE, STALE, Node
from .data_node import DataNode

if TYPE_CHECKING:
    from ..graph import Graph

MAX_AXES = 9
PLACEHOLDERS = ("name", "folder", "index", "file", "ext", "value") + tuple(f"value{k}" for k in range(1, MAX_AXES + 1))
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


def _events_sidecar(path: str) -> bool:
    """"<name>.events.csv" next to a recording "<name>.<ext>": the recording's events, not a recording itself."""
    if not path.lower().endswith(".events.csv"):
        return False
    stem = path[:-len(".events.csv")]
    return any(os.path.normcase(f) != os.path.normcase(path) for f in glob.glob(glob.escape(stem) + ".*"))


def expand_pattern(pattern: str) -> list[str]:
    """Recordings matching a glob pattern (sorted, readable formats only, folder readers -> folder)."""
    if not pattern:
        return []
    out, seen = [], set()
    for p in sorted(glob.glob(os.path.expanduser(pattern), recursive=True)):
        p = os.path.normpath(p)
        if os.path.isfile(p):
            if _events_sidecar(p):
                continue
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


def loop_vars(path: str | None, index: int, value=None, sweeping: bool = False) -> dict:
    """Placeholder values of one run (index starts at 1): its recording (none in a run without files: name "run<k>");
    `value` / sweeping: the swept value(s) of this run (a tuple of one value per parameter, or one value)."""
    if path:
        p = os.path.normpath(path)
        base = os.path.basename(p)
        stem, ext = os.path.splitext(base)
        out = {"name": stem, "folder": os.path.dirname(os.path.abspath(p)), "index": index, "file": base,
               "ext": ext.lstrip(".")}
    else:
        out = {"name": f"run{index}", "folder": "", "index": index, "file": f"run{index}", "ext": ""}
    if sweeping:
        values = list(value) if isinstance(value, (list, tuple)) else [value]
        out["value"] = file_value(values)
        out.update({f"value{k}": file_value(v) for k, v in enumerate(values, start=1)})
    return out


# parameter sweep ----------------------------------------------------------------------------------
def format_value(v) -> str:
    """A swept value as text: 100, 0.5, on / off, Butterworth."""
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def file_value(v) -> str:
    """format_value() made safe for a file name (several values: joined by "_")."""
    if isinstance(v, (list, tuple)):
        return "_".join(file_value(x) for x in v) or "value"
    return re.sub(r'[\\/:*?"<>|\s]+', "_", format_value(v)).strip("._") or "value"


def sweep_fields(node) -> list:
    """Parameters of a processor block that can be swept: numbers, check boxes and lists of choices (not hidden,
    not display-only, not picked from the data)."""
    from nims.framework.core import params as P
    spec = getattr(node, "spec", None)
    if spec is None or getattr(node, "params", None) is None:
        return []
    out = []
    for f in P.describe(spec.params_cls):
        if f.hidden or f.pick is not None or P.is_view_only(node.params, f.name):
            continue
        if f.type in (int, float, bool) or (f.choices and f.type is str):
            out.append(f)
    return out


def with_value(template: str, n_values: int = 1) -> str:
    """`template` with "_{value}" before its extension unless every swept value is in it already: {value}, or
    {value1} … {value<n_values>} (a name with only some of them would write the other combinations over it)."""
    fields = {f.split(":")[0].split("!")[0] for f in template_fields(template)}
    if "value" in fields or {f"value{k}" for k in range(1, n_values + 1)} <= fields:
        return template
    root, ext = os.path.splitext(template)
    return f"{root}_{{value}}{ext}"


def template_fields(template: str) -> set[str]:
    try:
        return {f for _, f, _, _ in string.Formatter().parse(template) if f}
    except ValueError:
        return set()


def has_placeholder(template: str) -> bool:
    return bool({f.split(":")[0].split("!")[0] for f in template_fields(template)} & set(PLACEHOLDERS))


def resolve_template(template: str, vars: dict) -> str:
    """Fill {name} / {folder} / {index} / {file} / {ext} (and {value} when sweeping); a relative result goes next
    to the recording."""
    if "value" in vars:
        template = with_value(template, sum(1 for k in vars if re.fullmatch(r"value\d+", k)))
    try:
        path = template.format_map(vars)
    except (KeyError, IndexError) as e:
        raise ValueError(f"Unknown placeholder {{{e.args[0]}}} in '{template}'. "
                         f"Use {', '.join('{' + p + '}' for p in PLACEHOLDERS)}.") from None
    except ValueError as e:
        raise ValueError(f"Invalid file name template '{template}': {e}") from None
    if not os.path.isabs(path):
        if not vars.get("folder"):
            raise ValueError(f"'{template}' is saved next to each recording, but a run without files has none: "
                             "choose a folder for it")
        path = os.path.join(vars["folder"], path)
    return os.path.normpath(path)


def _columns(sweep_columns) -> list[str]:
    if not sweep_columns:
        return []
    return [sweep_columns] if isinstance(sweep_columns, str) else [c for c in sweep_columns if c]


def _values(value, n: int) -> list:
    return list(value) if isinstance(value, (list, tuple)) else [value] * n


def status_table(rows: list[dict], sweep_columns=None, key: str = "file") -> TableData:
    """The status of every run; `sweep_columns`: one column per swept parameter after the first (`key`)."""
    sweep = _columns(sweep_columns)
    cols = [key] + sweep + STATUS_COLUMNS[1:]
    return TableData.from_records([{c: r.get(c if c != key else "file", "") for c in cols} for r in rows],
                                  columns=cols, ids=cols[:1 + len(sweep)], info=cols[1 + len(sweep):],
                                  source={"name": "For each file: status"})


def stack_tables(tables: list[TableData], names: list[str], name: str = "", sweep_columns=None,
                 values: list | None = None, key: str = "file") -> TableData:
    """Stack per-run tables with a first column `key` ("file"; "loop_file" if a table already has it); with a
    sweep, the swept values of each table follow, one column per parameter (values: one tuple per table). The first
    columns are id columns (see TableData.concat)."""
    sweep = _columns(sweep_columns)
    if sweep:
        out = []
        for tb, v in zip(tables, values):
            df, roles = tb.df, dict(tb.roles)
            for col, x in reversed(list(zip(sweep, _values(v, len(sweep))))):   # in order, after the key
                df = _with_column(df, col, x)
                roles[col] = "id" if tb.ids or tb.n_rows <= 1 else "info"
            out.append(TableData(df=df, source=tb.source, history=tb.history, roles=roles))
        tables = out
    if any(key in t.columns for t in tables):
        key = "loop_" + key
    out = TableData.concat(tables, key=key, keys=names, source={"name": name or "For each file"})
    if not tables:
        out = TableData.from_records([], columns=[key] + sweep, source={"name": name or "For each file"})
    return out


def _with_column(df, column: str, value):
    df = df.copy()
    if column in df.columns:
        df = df.drop(columns=[column])
    df.insert(0, column, value)
    return df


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
    PATTERN, FILES, NONE = "pattern", "files", "none"   # NONE: no recordings, the sweep's runs only
    DEFAULT_SIZE = (760.0, 340.0)
    MIN_SIZE = (580.0, 200.0)

    def __init__(self, inner: "Graph | None" = None, mode: str = "pattern", pattern: str = "",
                 files: list | None = None, workers: int = 0, preview: str = "", size=DEFAULT_SIZE,
                 sweep: dict | None = None, **kw):
        super().__init__(**kw)
        self.title = self.title or "For each file"
        if inner is None:
            from ..graph import Graph
            inner = Graph()
        self.inner = inner
        self.inner.parent = self
        self.mode = mode if mode in (self.PATTERN, self.FILES, self.NONE) else self.PATTERN
        self.pattern = pattern or ""
        self.files = [str(f) for f in (files or [])]
        self.workers = int(workers or 0)
        self.preview = preview or ""
        self.size = (max(self.MIN_SIZE[0], float(size[0])), max(self.MIN_SIZE[1], float(size[1])))
        self.sweep = _clean_sweep(sweep)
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

    # parameter sweep ----------------------------------------------------------------------------
    def sweep_targets(self) -> list:
        """(block, its ParamField) of every swept parameter, in order; None where the block / parameter is gone."""
        out = []
        for axis in self.sweep or []:
            node = next((n for n in self.inner.iter_all() if n.id == axis["node"]), None)
            field = next((f for f in sweep_fields(node) if f.name == axis["param"]), None) if node else None
            out.append((node, field) if field is not None else None)
        return out

    def sweep_target(self):
        """(block, ParamField) of the first swept parameter; None without a sweep or when any of them is gone."""
        targets = self.sweep_targets()
        return targets[0] if targets and all(targets) else None

    def sweep_combos(self) -> list[tuple]:
        """Every combination of the swept values (one tuple per run of a file), in order: the grid."""
        if not self.sweep:
            return []
        return list(itertools.product(*[axis["values"] for axis in self.sweep]))

    def sweep_values(self) -> list:
        """The values of a one-parameter sweep; with several parameters, their combinations (tuples)."""
        if not self.sweep:
            return []
        return list(self.sweep[0]["values"]) if len(self.sweep) == 1 else self.sweep_combos()

    def sweep_columns(self) -> list[str | None]:
        """Column name of each swept parameter: "<block>: <parameter label>" (None where its block is gone); two
        blocks of the same title get "<block> (2)" … so every column is its own."""
        names = [f"{t[0].title}: {t[1].label}" if t else None for t in self.sweep_targets()]
        out, seen = [], {}
        for name, t in zip(names, self.sweep_targets()):
            if name is not None and names.count(name) > 1:
                seen[name] = seen.get(name, 0) + 1
                if seen[name] > 1:
                    name = f"{t[0].title} ({seen[name]}): {t[1].label}"
            out.append(name)
        return out

    def sweep_column(self) -> str | None:
        """The swept parameters' column names, joined (for messages); None when one is gone."""
        cols = self.sweep_columns()
        return ", ".join(cols) if cols and all(cols) else None

    def runs_text(self, n_files: int | None = None) -> str:
        sizes = [len(axis["values"]) for axis in self.sweep or []]
        combos = math.prod(sizes) if sizes else 1
        grid = " × ".join(str(k) for k in sizes)
        if self.mode == self.NONE:
            return f"{grid} = {combos} run{'s' if combos != 1 else ''}" if sizes else "no runs (add a sweep)"
        n = len(self.listed_files()) if n_files is None else n_files
        files = f"{n} file{'s' if n != 1 else ''}"
        if not sizes:
            return files
        what = f"{grid} value{'s' if combos != 1 else ''}" if len(sizes) == 1 else grid
        return f"{files} × {what} = {n * combos} runs"

    def set_sweep(self, node_id, param: str | None = None, values: list | None = None):
        """One swept parameter: set_sweep(block id, parameter, values); several (a grid): set_sweep([{"node", "param",
        "values"}, …])."""
        axes = node_id if isinstance(node_id, list) else [{"node": node_id, "param": param, "values": values}]
        new = _clean_sweep(axes)
        if new != self.sweep:
            self.sweep = new
            self.changed()

    def clear_sweep(self):
        if self.sweep is not None:
            self.sweep = None
            self.changed()

    # files ----------------------------------------------------------------------------------
    def resolved_files(self) -> list[str]:
        """The recordings to process. A pattern never picks up files that the frame's own Save blocks
        write (e.g. "*.npz" with a Save block "{name}_filt.npz" next to the recordings)."""
        if self.mode == self.NONE:
            return []
        if self.mode == self.FILES:
            return [os.path.normpath(f) for f in self.files if f]
        files = expand_pattern(self.pattern)
        templates = [n.path for n in self.inner.iter_all()
                     if getattr(n, "mode", None) == "save" and isinstance(getattr(n, "path", None), str)
                     and has_placeholder(n.path)]
        if not templates or not files:
            return files
        produced = set()
        values = self.sweep_combos() if self.sweep else [None]
        for i, f in enumerate(files):
            for value in values:
                v = loop_vars(f, i + 1, value, sweeping=bool(self.sweep))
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
        if self.mode == self.NONE:
            return "(no files: the sweep's runs only)"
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
            self.mode = mode if mode in (self.PATTERN, self.FILES, self.NONE) else self.PATTERN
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
        if self.sweep:
            out["sweep"] = " · ".join(f"{col or '(block gone)'}: " + ", ".join(format_value(v) for v in axis["values"])
                                      for col, axis in zip(self.sweep_columns(), self.sweep))
            out["runs"] = self.runs_text(len(files))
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
                    files=list(self.files), workers=self.workers, preview=self.preview, size=list(self.size),
                    sweep=[dict(axis, values=list(axis["values"])) for axis in self.sweep] if self.sweep else None)

    @classmethod
    def from_dict(cls, d):
        from ..graph import Graph
        n = cls(inner=Graph.from_dict(d.get("inner", {})), mode=d.get("mode", cls.PATTERN),
                pattern=d.get("pattern", ""), files=d.get("files") or [], workers=d.get("workers", 0),
                preview=d.get("preview", ""), size=d.get("size") or cls.DEFAULT_SIZE, sweep=d.get("sweep"))
        n._load_common(d)
        return n


def _clean_sweep(sweep) -> list | None:
    """The sweep as a list of parameters ({"node", "param", "values"}); a single dict (a workspace saved before grids
    existed) is one parameter. None: no sweep."""
    axes = [sweep] if isinstance(sweep, dict) else list(sweep or [])
    out, seen = [], set()
    for axis in axes:
        if not isinstance(axis, dict) or not axis.get("node") or not axis.get("param"):
            continue
        key = (str(axis["node"]), str(axis["param"]))
        if key in seen:          # the same parameter twice: the first one counts
            continue
        seen.add(key)
        out.append({"node": key[0], "param": key[1], "values": list(axis.get("values") or [])})
    return out[:MAX_AXES] or None


def swept_params(node, param: str, value):
    """`node`'s params with `param` set to `value` (typed like the parameter)."""
    field = next((f for f in sweep_fields(node) if f.name == param), None)
    if field is None:
        raise ValueError(f"'{node.title}' has no parameter '{param}' to sweep")
    return dataclasses.replace(node.params, **{field.name: coerce_value(field, value)})


def coerce_value(field, value):
    """A swept value typed like its parameter."""
    if field.type is bool:
        return bool(value)
    if field.type is int:
        return int(round(float(value)))
    if field.type is float:
        return float(value)
    return str(value)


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
           "format_value", "file_value", "sweep_fields", "swept_params", "with_value", "coerce_value",
           "enclosing_frame", "expand_pattern", "has_placeholder", "inside_loop", "loop_vars", "reader_for",
           "resolve_template", "stack_tables", "status_table"]
