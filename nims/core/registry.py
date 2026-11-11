"""Registries for processors (pipeline functions) and readers (file loaders).

Adding a new processing block = one new file in nims/processing/<category>/ with one
decorated function:

    @processor("Frequency filter", inputs={"in": SignalData}, outputs={"out": SignalData},
               params=FrequencyFilterParams, category="Filter")
    def frequency_filter(p: FrequencyFilterParams, **inputs) -> SignalData: ...

Inputs are passed as keyword arguments named after the input ports ("in" is a Python
keyword, hence **inputs). A single-output processor returns the object; multi-output
returns a dict.

Ports
  * Variadic inputs: a key ending in "*" (e.g. {"in*": SignalData}) shows ports in1, in2, ...
    with one free port more than connected; the function receives inputs["in"] = [values in
    port-number order].
  * Optional inputs: a key ending in "?" (e.g. {"spikes?": SpikeData}) may stay unconnected;
    the function then receives inputs["spikes"] = None.
  * Parameter-dependent outputs: pass outputs_fn=lambda params: {...}. Links from outputs that
    disappear are removed; outputs nobody connects to are simply dropped.

Viewer blocks (@viewer): same as a processor (optional outputs), but the block opens a live
window (registered in nims.gui.viewers) that shows its inputs/outputs and edits its params.
A processor may also name an editor window (window="Channel editor"): double-clicking the block
then opens that window instead of the parameter dialog; the block keeps its processor shape.
describe=fn(params) -> [(key, text), ...] gives the short lines shown on the block face instead of
the raw parameter values (e.g. "out1: 0–10 s"); the block then shows them with an "Edit…" button.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import pkgutil
import sys
from dataclasses import dataclass, field
from typing import Callable

from nims.data import DataObject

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
        return {k[:-1]: t for k, t in self.inputs.items() if k.endswith("*")}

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

    def matches(self, ext: str) -> bool:
        ext = ext.lower().lstrip(".")
        if self.matcher is not None:
            return bool(self.matcher(ext))
        return ext in self.extensions


PROCESSORS: dict[str, ProcessorSpec] = {}
# Old block names -> current names, so saved workspaces / templates keep loading after a rename.
RENAMED: dict[str, str] = {"Channel divider": "Channel editor"}
# Old block name -> fn(saved params dict) -> params dict of the current block (when a rename also
# changed the settings, e.g. two blocks merged into one).
PARAM_UPGRADES: dict[str, Callable[[dict], dict]] = {}
# Removed block name -> what to use instead (shown on the block when an old workspace still has it).
REMOVED: dict[str, str] = {
    "Select": "use a Channel editor (channels) and a Time editor (time range)",
    "Spike Viewer": "use Spike Detection → Spike Clustering → Spike Curation",
}
READERS: dict[str, ReaderSpec] = {}


def processor(name: str, *, inputs: dict[str, type], outputs: dict[str, type] | None = None,
              params: type = NoParams, category: str = "General", shape: str = "triangle",
              outputs_fn: Callable | None = None, window: str | None = None,
              describe: Callable | None = None):
    def deco(func):
        PROCESSORS[name] = ProcessorSpec(name=name, func=func, params_cls=params, inputs=dict(inputs),
                                         outputs=dict(outputs or {}), category=category,
                                         doc=(func.__doc__ or "").strip(), shape=shape, outputs_fn=outputs_fn,
                                         window=window, describe_fn=describe)
        return func
    return deco


def viewer(name: str, *, inputs: dict[str, type], outputs: dict[str, type] | None = None,
           params: type = NoParams, category: str = "General", window: str | None = None,
           outputs_fn: Callable | None = None, doc: str = ""):
    """A computing block with its own window (window = the block name unless given): the same as
    @processor(..., window=name). Drawn like every computing block; display-only blocks use view()."""
    def deco(func):
        PROCESSORS[name] = ProcessorSpec(name=name, func=func, params_cls=params, inputs=dict(inputs),
                                         outputs=dict(outputs or {}), category=category,
                                         doc=doc or ((func.__doc__ or "").strip() if func else ""),
                                         window=window or name, outputs_fn=outputs_fn)
        return func
    return deco


def view(name: str, *, inputs: dict[str, type], outputs: dict[str, type] | None = None,
         params: type = NoParams, icon: str = "", doc: str = ""):
    """Register a display-only view block (category "Viewer", kind "view"): it shows its input in its window
    and makes no result (an output, if any, is the input passed through). `icon`: what the monitor drawn on the
    canvas shows (nims/gui/canvas/items/viewer_item.py: "traces", "spectrum", "table", …)."""
    def deco(func):
        PROCESSORS[name] = ProcessorSpec(name=name, func=func, params_cls=params, inputs=dict(inputs),
                                         outputs=dict(outputs or {}), category="Viewer",
                                         doc=doc or ((func.__doc__ or "").strip() if func else ""),
                                         shape="view", kind="view", window=name, icon=icon)
        return func
    return deco


def reader(name: str, *, extensions: list[str] = (), folder: bool = False, description: str = "",
           matcher: Callable | None = None, probe: Callable | None = None):
    def deco(func):
        READERS[name] = ReaderSpec(name=name, func=func, extensions=[e.lower() for e in extensions],
                                   folder=folder, description=description, matcher=matcher, probe=probe)
        return func
    return deco


def reader_probe(name: str):
    """Attach a metadata-only probe to an already registered reader (put it below the reader)."""
    def deco(func):
        READERS[name].probe = func
        return func
    return deco


def find_reader(path: str) -> ReaderSpec | None:
    ext = os.path.splitext(path)[1]
    for spec in READERS.values():
        if spec.matches(ext):
            return spec
    return None


def types_compatible(src: type, dst: type) -> bool:
    """An output of type `src` may feed an input of type `dst`."""
    return issubclass(src, dst) or issubclass(dst, src)


_loaded = False


def import_all(package_name: str):
    """Import every module of a package, recursing into sub-packages (skips _private modules)."""
    pkg = importlib.import_module(package_name)
    for m in pkgutil.walk_packages(pkg.__path__, prefix=f"{package_name}."):
        if not m.name.rsplit(".", 1)[-1].startswith("_"):
            importlib.import_module(m.name)


def load_plugins(extra_dirs: list[str] | None = None):
    """Import built-in readers/processors, plus any .py files in NIMS_PLUGIN_PATH dirs."""
    global _loaded
    if _loaded:
        return
    _loaded = True
    import_all("nims.io.readers")
    import_all("nims.processing")
    import_all("nims.viewers")
    import_all("nims.io.writers")

    dirs = list(extra_dirs or [])
    env = os.environ.get("NIMS_PLUGIN_PATH")
    if env:
        dirs += env.split(os.pathsep)
    for d in dirs:
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if fn.endswith(".py") and not fn.startswith("_"):
                mod_name = f"nims_plugin_{os.path.splitext(fn)[0]}"
                spec = importlib.util.spec_from_file_location(mod_name, os.path.join(d, fn))
                mod = importlib.util.module_from_spec(spec)
                sys.modules[mod_name] = mod
                try:
                    spec.loader.exec_module(mod)
                except Exception as e:  # a broken plugin must not kill the app
                    print(f"[nims] failed to load plugin {fn}: {e}")
