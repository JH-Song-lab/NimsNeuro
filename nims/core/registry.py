"""Registries for processors (pipeline functions) and readers (file loaders).

Adding a new processing block = one new file in nims/processing/<category>/ with one
decorated function:

    @processor("Bandpass", inputs={"in": SignalData}, outputs={"out": SignalData},
               params=BandpassParams, category="Filter")
    def bandpass(p: BandpassParams, **inputs) -> SignalData: ...

Inputs are passed as keyword arguments named after the input ports ("in" is a Python
keyword, hence **inputs). A single-output processor returns the object; multi-output
returns a dict.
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
    func: Callable
    params_cls: type
    inputs: dict[str, type]
    outputs: dict[str, type]
    category: str = "General"
    doc: str = ""
    shape: str = "triangle"

    def run(self, params, inputs: dict[str, DataObject]) -> dict[str, DataObject]:
        result = self.func(params, **inputs)
        if len(self.outputs) == 1 and not isinstance(result, dict):
            return {next(iter(self.outputs)): result}
        return result


@dataclass
class ReaderSpec:
    name: str
    func: Callable                 # func(path) -> DataObject
    extensions: list[str]          # lowercase, without dot; may be regex-free literal
    folder: bool = False           # the data is a whole folder (e.g. TDT block)
    description: str = ""
    matcher: Callable | None = field(default=None)  # optional custom ext matcher

    def matches(self, ext: str) -> bool:
        ext = ext.lower().lstrip(".")
        if self.matcher is not None:
            return bool(self.matcher(ext))
        return ext in self.extensions


PROCESSORS: dict[str, ProcessorSpec] = {}
READERS: dict[str, ReaderSpec] = {}


def processor(name: str, *, inputs: dict[str, type], outputs: dict[str, type],
              params: type = NoParams, category: str = "General", shape: str = "triangle"):
    def deco(func):
        PROCESSORS[name] = ProcessorSpec(name=name, func=func, params_cls=params, inputs=dict(inputs),
                                         outputs=dict(outputs), category=category,
                                         doc=(func.__doc__ or "").strip(), shape=shape)
        return func
    return deco


def reader(name: str, *, extensions: list[str] = (), folder: bool = False, description: str = "",
           matcher: Callable | None = None):
    def deco(func):
        READERS[name] = ReaderSpec(name=name, func=func, extensions=[e.lower() for e in extensions],
                                   folder=folder, description=description, matcher=matcher)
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
