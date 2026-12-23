"""Registries for processors (pipeline functions) and readers (file loaders).

Adding a new block = one new file in nims/modules/<menu>/ with one decorated function:

    # nims/modules/processor/filter/frequency_filter.py  -> menu Processor > Filter
    @processor("Frequency filter", inputs={"in": SignalData}, outputs={"out": SignalData},
               params=FrequencyFilterParams)
    def frequency_filter(p: FrequencyFilterParams, **inputs) -> SignalData: ...

The menu comes from the folder (category_of): modules/processor/<sub>/ -> Processor > <Sub>,
modules/editor/ -> Data Editor, modules/statistics/ -> Statistics, modules/viewer/ -> Viewer.
Module files outside this project (the module library, a project's modules folder: user_modules.py) use the
same folders. `category=` is only for blocks defined elsewhere (tests).
A block's window lives next to it as <block file>_window.py and is imported only when the GUI starts.

Inputs are passed as keyword arguments named after the input ports ("in" is a Python
keyword, hence **inputs). A single-output processor returns the object; multi-output
returns a dict.

Ports
  * Variadic inputs: a key ending in "*" (e.g. {"in*": SignalData}) shows ports in1, in2, ...
    with one free port more than connected; the function receives inputs["in"] = [values in
    port-number order].
  * Grouped inputs (group comparisons): a key ending in "**" (e.g. {"in**": TableData}) splits the input side into
    group sections; each section has ports that grow like a variadic input, and a new empty section appears once
    the last one is used (groups=(fewest sections shown, most sections or None)). Ports are named
    <base><group>.<n> ("in1.1", "in1.2", "in2.1"): numbers stay as they are when other links go, so links and
    settings saved with them keep pointing at the same input. The function receives inputs["in"] =
    {group: {port: value, ...}, ...} (groups and ports in number order; groups without links left out).
    group_names=fn(params) -> {group: name} names the sections on the block (default A, B, C, …).
  * Optional inputs: a key ending in "?" (e.g. {"spikes?": SpikeData}) may stay unconnected;
    the function then receives inputs["spikes"] = None.
  * Parameter-dependent outputs: pass outputs_fn=lambda params: {...}. Links from outputs that
    disappear are removed; outputs nobody connects to are simply dropped.

Viewer blocks (@viewer): same as a processor (optional outputs), but the block opens a live
window (registered in nims.framework.gui.windows) that shows its inputs/outputs and edits its params.
A processor may also name an editor window (window="Channel editor"): double-clicking the block
then opens that window instead of the parameter dialog; the block keeps its processor shape.
describe=fn(params) -> [(key, text), ...] gives the short lines shown on the block face instead of
the raw parameter values (e.g. "out1: 0–10 s"); the block then shows them with an "Edit…" button.

Large recordings (nims/framework/datatype/lazy.py)
  * lazy=True: the block also takes signals whose samples are still in the file (SignalData.data is a
    FileArray) and reads only what it needs. Without it (every block by default) the engine reads such inputs
    first, so the block gets numpy arrays as always. View blocks are lazy (they only pass their input on).
  * memory=fn(params, inputs) -> bytes: how much memory the block needs for these inputs, at most at any moment of
    its run (what it allocates: copies, float64 work, the outputs). The engine checks it fits before the block
    runs (nims/framework/core/memory_guard.py) and adds the part still in files when the block is not lazy (it
    reads that first); a lazy block counts its own reads. Without it the estimate is 3 × the inputs (+ 1 × the
    part still in files). tests/contract/test_block_memory.py runs every signal block and checks the number
    against what it really allocates.
  * output=fn(params, inputs) -> bytes: how big the result is (for the Run check and For each, which count what
    each block's result keeps in memory). Without it: nothing for blocks giving only tables / events, else the
    input's size (or the need, when smaller).
  * stream=: how the block handles a long signal still in its file (implies lazy=True):
      "chunk"     each piece of the output from a piece of the input (with a margin): returns a ComputedArray,
                  nothing is computed until someone reads a part (Save, a RAM block on disk, a view, the next block)
      "two_pass"  first goes over the input once (statistics, a fit, filter states), then works like "chunk"
      "reduce"    reads the input in parts and returns something small (e.g. spikes)
    Not given ("whole"): the block needs the whole input in memory (read first, if it fits). The result must be
    the same as computing on the whole signal in memory (bit for bit); a block that cannot do that stays "whole".
"""
from __future__ import annotations

import functools
import importlib
import os
import pkgutil
from dataclasses import dataclass, field
from typing import Callable

from nims.framework.datatype import DataObject

from .params import NoParams


@dataclass
class ProcessorSpec:
    name: str
    func: Callable | None
    params_cls: type
    inputs: dict[str, type]
    outputs: dict[str, type]
    category: str = "General"
    doc: str = ""
    shape: str = "triangle"
    kind: str = "processor"                  # "processor" (computes; may have a window) or "view" (display only)
    window: str | None = None                # the block's window (registered under this name), if it has one
    outputs_fn: Callable | None = None       # params -> {port: type}; overrides `outputs`
    describe_fn: Callable | None = None      # params -> [(key, text)]: block face summary
    icon: str = ""                           # view blocks: what the monitor on the canvas shows ("traces", …)
    lazy: bool = False                       # takes signals still in their file (module docstring)
    memory: Callable | None = None           # (params, inputs) -> bytes the block needs
    output: Callable | None = None           # (params, inputs) -> bytes its result keeps
    stream: str = "whole"                    # "chunk" / "two_pass" / "reduce" / "whole" (module docstring)
    needs_approval: str | None = None        # the parameter holding code it runs: runs only approved code
                                             # (nims/framework/core/code_approval.py)
    groups: tuple = (2, None)                # grouped inputs: (fewest sections shown, most sections or None)
    group_names_fn: Callable | None = None   # params -> {group number: name} for grouped inputs

    @property
    def submenu(self) -> str:
        """Sub-menu of a block in a sub-folder of a menu folder (statistics/two_groups/ -> "Two groups"), else ""."""
        folders = _folders(getattr(self.func, "__module__", "") or "")
        return folder_label(folders[1]) if folders and len(folders) >= 2 and folders[0] in MENU_FOLDERS else ""

    def describe(self, params) -> list[tuple[str, str]]:
        """Block face lines from describe_fn (never raises: params may be half-typed)."""
        if self.describe_fn is None or params is None:
            return []
        try:
            return [(str(k), str(v)) for k, v in self.describe_fn(params)]
        except Exception as e:
            return [("?", f"{type(e).__name__}: {e}")]

    def variadic(self) -> dict[str, type]:
        """Variadic input bases: {"in": SignalData} for an input key "in*"."""
        return {k[:-1]: t for k, t in self.inputs.items() if k.endswith("*") and not k.endswith("**")}

    def grouped(self) -> dict[str, type]:
        """Grouped input bases: {"in": TableData} for an input key "in**"."""
        return {k[:-2]: t for k, t in self.inputs.items() if k.endswith("**")}

    def group_names(self, params) -> dict[int, str]:
        """Names of the group sections the block gives (never raises); missing ones are A, B, C, …"""
        if self.group_names_fn is None or params is None:
            return {}
        try:
            return {int(g): str(n) for g, n in (self.group_names_fn(params) or {}).items() if str(n).strip()}
        except Exception:
            return {}

    def port_role(self, port: str) -> tuple:
        """What an input port is: ("fixed", port) / ("variadic", base) / ("grouped", base, group, n) / ("", port)."""
        if port in self.fixed_inputs():
            return ("fixed", port)
        for base in self.grouped():
            g = parse_group_port(base, port)
            if g is not None:
                return ("grouped", base, g[0], g[1])
        for base in self.variadic():
            if port.startswith(base) and port[len(base):].isdigit():
                return ("variadic", base)
        return ("", port)

    def fixed_inputs(self) -> dict[str, type]:
        """Non-variadic inputs by port name (optional ones without their '?')."""
        return {k.rstrip("?"): t for k, t in self.inputs.items() if not k.endswith("*")}

    def optional_inputs(self) -> set[str]:
        return {k[:-1] for k in self.inputs if k.endswith("?")}

    def outputs_for(self, params) -> dict[str, type]:
        if self.outputs_fn is not None and params is not None:
            return dict(self.outputs_fn(params))
        return dict(self.outputs)

    def run(self, params, inputs: dict) -> dict[str, DataObject]:
        if self.func is None:
            return {}
        result = self.func(params, **inputs)
        outs = self.outputs_for(params)
        if len(outs) == 1 and not isinstance(result, dict):
            return {next(iter(outs)): result}
        return result or {}


def group_port(base: str, group: int, n: int) -> str:
    """Name of port `n` of group section `group` of grouped input `base`: "in2.1"."""
    return f"{base}{int(group)}.{int(n)}"


def parse_group_port(base: str, port: str) -> tuple[int, int] | None:
    """(group, n) of a grouped port name of `base` ("in2.1" -> (2, 1)), else None."""
    if not port.startswith(base):
        return None
    g, dot, n = port[len(base):].partition(".")
    if dot and g.isdigit() and n.isdigit() and int(g) >= 1 and int(n) >= 1:
        return int(g), int(n)
    return None


GROUP_COLORS = ["#1e88e5", "#e53935", "#43a047", "#8e24aa", "#fb8c00", "#00897b", "#6d4c41", "#d81b60"]


def group_color(group: int) -> str:
    """Colour of group section `group` (the block's port names and its window's plots use the same)."""
    return GROUP_COLORS[(int(group) - 1) % len(GROUP_COLORS)]


def group_letter(group: int) -> str:
    """Default name of group section `group`: A, B, …, Z, AA, AB, …"""
    out, k = "", int(group)
    while k > 0:
        k, r = divmod(k - 1, 26)
        out = chr(ord("A") + r) + out
    return out


@dataclass
class ReaderSpec:
    name: str
    func: Callable                 # func(path) -> DataObject
    extensions: list[str]          # lowercase, without dot; may be regex-free literal
    folder: bool = False           # the data is a whole folder (e.g. TDT block)
    description: str = ""
    matcher: Callable | None = field(default=None)  # optional custom ext matcher
    # probe(path) -> {"kind": "signal", "summary": {...}, "header": {...}} without loading the data.
    # Lets a data block show its metadata while the samples stay on disk until a block needs them.
    probe: Callable | None = field(default=None)
    # False: never chosen automatically for a file, only picked by hand (data block ▸ Read as), e.g. a CSV
    # read as a table instead of a signal
    auto: bool = True

    def matches(self, ext: str) -> bool:
        ext = ext.lower().lstrip(".")
        if self.matcher is not None:
            return bool(self.matcher(ext))
        return ext in self.extensions


PROCESSORS: dict[str, ProcessorSpec] = {}
READERS: dict[str, ReaderSpec] = {}

MODULES_PACKAGE = "nims.modules"
USER_PACKAGE = "nims_user"         # module files from outside: nims_user.library.<folders>.<file>, nims_user.project...
WINDOW_SUFFIX = "_window"          # <block file>_window.py: the block's window (needs Qt; loaded with the GUI)
MENU_FOLDERS = {"editor": "Data Editor", "statistics": "Statistics", "viewer": "Viewer"}


FOLDER_LABELS = {"many_groups": "3+ groups", "p_values": "p-values"}   # menu texts that cannot be a folder name (Python package)


def folder_label(folder: str) -> str:
    """Menu text of a sub-folder: "spike" -> "Spike", "my_tools" -> "My tools"."""
    return FOLDER_LABELS.get(folder) or folder.replace("_", " ").strip().capitalize()


def _folders(module_name: str) -> list[str] | None:
    """Folders of a module file under nims/modules or a user modules folder (None: defined elsewhere)."""
    parts = module_name.split(".")
    if module_name.startswith(MODULES_PACKAGE + "."):
        return parts[2:-1]
    if parts[0] == USER_PACKAGE and len(parts) > 2:
        return parts[2:-1]
    return None


def category_of(module_name: str, given: str | None = None) -> str:
    """Menu of a block, from the folder of its file under nims/modules or a user modules folder (see the module
    docstring). Blocks defined elsewhere use `given` (tests), else "General"."""
    folders = _folders(module_name)
    if folders is None:
        return given or "General"
    if folders and folders[0] in MENU_FOLDERS:
        return MENU_FOLDERS[folders[0]]
    if len(folders) >= 2 and folders[0] == "processor":
        return folder_label(folders[1])
    return given or "General"


def processor(name: str, *, inputs: dict[str, type], outputs: dict[str, type] | None = None,
              params: type = NoParams, category: str | None = None, shape: str = "triangle",
              outputs_fn: Callable | None = None, window: str | None = None,
              describe: Callable | None = None, lazy: bool = False, memory: Callable | None = None,
              stream: str = "whole", output: Callable | None = None, needs_approval: str | None = None,
              groups: tuple = (2, None), group_names: Callable | None = None):
    _check_stream(stream)
    if groups[0] < 1 or (groups[1] is not None and groups[1] < groups[0]):
        raise ValueError(f"groups={groups!r}: (fewest sections ≥ 1, most sections ≥ fewest or None)")
    def deco(func):
        PROCESSORS[name] = ProcessorSpec(name=name, func=func, params_cls=params, inputs=dict(inputs),
                                         outputs=dict(outputs or {}),
                                         category=category_of(func.__module__, category),
                                         doc=(func.__doc__ or "").strip(), shape=shape, outputs_fn=outputs_fn,
                                         window=window, describe_fn=describe, lazy=lazy or stream != "whole",
                                         memory=memory, stream=stream, output=output,
                                         needs_approval=needs_approval, groups=tuple(groups),
                                         group_names_fn=group_names)
        return func
    return deco


def viewer(name: str, *, inputs: dict[str, type], outputs: dict[str, type] | None = None,
           params: type = NoParams, category: str | None = None, window: str | None = None,
           outputs_fn: Callable | None = None, doc: str = "", lazy: bool = False,
           memory: Callable | None = None, stream: str = "whole", output: Callable | None = None):
    """A computing block with its own window (window = the block name unless given): the same as
    @processor(..., window=name). Drawn like every computing block; display-only blocks use view()."""
    def deco(func):
        PROCESSORS[name] = ProcessorSpec(name=name, func=func, params_cls=params, inputs=dict(inputs),
                                         outputs=dict(outputs or {}),
                                         category=category_of(func.__module__, category),
                                         doc=doc or ((func.__doc__ or "").strip() if func else ""),
                                         window=window or name, outputs_fn=outputs_fn,
                                         lazy=lazy or stream != "whole", memory=memory, stream=stream,
                                         output=output)
        return func
    return deco


def view(name: str, *, inputs: dict[str, type], outputs: dict[str, type] | None = None,
         params: type = NoParams, icon: str = "", doc: str = ""):
    """Register a display-only view block (category "Viewer", kind "view"): it shows its input in its window
    and makes no result (an output, if any, is the input passed through). `icon`: what the monitor drawn on the
    canvas shows (nims/framework/gui/canvas/items/viewer_item.py: "traces", "spectrum", "table", …)."""
    def deco(func):
        PROCESSORS[name] = ProcessorSpec(name=name, func=func, params_cls=params, inputs=dict(inputs),
                                         outputs=dict(outputs or {}), category="Viewer",
                                         doc=doc or ((func.__doc__ or "").strip() if func else ""),
                                         shape="view", kind="view", window=name, icon=icon, lazy=True,
                                         memory=_nothing)
        return func
    return deco


def _nothing(_params, _inputs) -> int:
    return 0


STREAM_KINDS = ("whole", "chunk", "two_pass", "reduce")


def _check_stream(stream: str):
    if stream not in STREAM_KINDS:
        raise ValueError(f"stream={stream!r}: use one of {', '.join(STREAM_KINDS)}")


def units_from_electrodes(value):
    """A reader's result with each channel's unit (ChannelData.unit / channel_units) taken from what the file says
    of its electrodes ("unit"), where the reader left them unset: voltages are µV once read, so a channel in another
    unit (an aux input in V, a stim line with none, an accelerometer in g) gets that unit. When every channel has the
    same such unit it becomes the data's unit. Dicts of outputs: each one."""
    from nims.framework.datatype import ChannelData
    from nims.framework.datatype.channel_data import MICROVOLT, VOLTAGE_UNITS
    if isinstance(value, dict):
        return {k: units_from_electrodes(v) for k, v in value.items()}
    if not isinstance(value, ChannelData) or value.channel_units or value.unit != MICROVOLT or not value.electrodes:
        return value
    other = {}
    for cid in value.channels:
        u = str(value.electrode(cid).get("unit") or "").strip()
        if u and u.lower() not in VOLTAGE_UNITS:
            other[str(cid)] = "a.u." if u.lower() in ("none", "unitless", "1") else u
    if not other:
        return value
    if len(other) == value.n_channels and len(set(other.values())) == 1:
        value.unit = next(iter(other.values()))
    else:
        value.channel_units = other
    return value


def reader(name: str, *, extensions: list[str] = (), folder: bool = False, description: str = "",
           matcher: Callable | None = None, probe: Callable | None = None, auto: bool = True):
    """auto=False: the reader is only used when chosen on the data block (Read as), never picked by itself.

    A reader may leave the samples in the file (SignalData(data=FileArray(...)), nims/framework/datatype/lazy.py);
    what it returns goes through settle() here, the one place that decides whether the file is read at once
    (small enough: read now, as before) or stays in the file. The decorated name is that settled function."""
    def deco(func):
        @functools.wraps(func)
        def read(path, *args, **kwargs):
            from nims.framework.datatype.lazy import settle
            return settle(units_from_electrodes(func(path, *args, **kwargs)))
        READERS[name] = ReaderSpec(name=name, func=read, extensions=[e.lower() for e in extensions],
                                   folder=folder, description=description, matcher=matcher, probe=probe, auto=auto)
        return read
    return deco


def reader_probe(name: str):
    """Attach a metadata-only probe to an already registered reader (put it below the reader)."""
    def deco(func):
        READERS[name].probe = func
        return func
    return deco


def find_reader(path: str) -> ReaderSpec | None:
    """The reader used for a file by itself (readers with auto=False are left out)."""
    return next((spec for spec in readers_for(path) if spec.auto), None)


def readers_for(path: str) -> list[ReaderSpec]:
    """Every reader that can open the file: the automatic ones first (the data block's Read as choice)."""
    ext = os.path.splitext(path)[1]
    found = [spec for spec in READERS.values() if spec.matches(ext)]
    return [s for s in found if s.auto] + [s for s in found if not s.auto]


def types_compatible(src: type, dst: type) -> bool:
    """An output of type `src` may feed an input of type `dst`."""
    return issubclass(src, dst) or issubclass(dst, src)


_loaded = False


def import_all(package_name: str, windows: bool | None = None):
    """Import every module of a package, recursing into sub-packages (skips _private modules).
    windows: None = all modules, False = all but the *_window ones, True = only the *_window ones."""
    pkg = importlib.import_module(package_name)
    for m in pkgutil.walk_packages(pkg.__path__, prefix=f"{package_name}."):
        last = m.name.rsplit(".", 1)[-1]
        if last.startswith("_") or (m.ispkg and windows):
            continue
        if windows is not None and not m.ispkg and last.endswith(WINDOW_SUFFIX) != windows:
            continue
        importlib.import_module(m.name)


def load_plugins():
    """Import every module under nims/modules (blocks, readers, writers; not their windows), then the module
    library's files (user_modules.py; a project's own modules are loaded when it is opened)."""
    global _loaded
    if _loaded:
        return
    _loaded = True
    import_all(MODULES_PACKAGE, windows=False)
    from . import user_modules
    user_modules.load_library()
