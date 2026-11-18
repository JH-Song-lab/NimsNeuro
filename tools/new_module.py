"""Make a new NIMS module from a template: the source file(s) in the right folder plus a test that passes.

    python tools/new_module.py                                   # asks kind, name, category
    python tools/new_module.py block "Spike Blanking" --category Preprocess
    python tools/new_module.py form-block "Channel Gain" --category Filter
    python tools/new_module.py viewer "Burst Viewer"
    python tools/new_module.py view "ISI View"
    python tools/new_module.py reader "Plexon PL2" --ext pl2
    python tools/new_module.py writer "Plain text" --ext txt
    python tools/new_module.py datatype "Burst"

Kinds
    block       processing block: Continuous in -> Continuous out, number parameters
    form-block  processing block with an editor window (Settings form): channel picker, block-face summary
    viewer      block with its own live window (Qt-free compute + window), in the Processor menu
    view        view block: shows one data type, no result (Viewer menu, right-click View ▸)
    reader      file format reader (Data block)
    writer      file format writer (Save block)
    datatype    a new data type that flows between blocks

Files go to nims/modules/<menu>/ (the folder is the menu: --category Preprocess -> modules/processor/
preprocess/, "Data Editor" -> modules/editor/, Statistics -> modules/statistics/, views -> modules/viewer/),
a block's window next to it as <block>_window.py. Existing files are never overwritten. tests/contract
checks every new module by itself (runs on sample data, keeps its input, saves, its window opens …); the
generated test (tests/modules/<same folders> or tests/io/) is only for what the module computes. `python tests/run_tests.py --changed` runs both.
See docs/DEVELOPING.md for what to change in each template.
"""
from __future__ import annotations

import argparse
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# menu -> folder under nims/modules/ (any other category is a Processor sub-menu: processor/<slug>)
TOP_FOLDERS = {"Data Editor": "editor", "Statistics": "statistics", "Viewer": "viewer"}
CATEGORIES = ["Filter", "Preprocess", "Events", "Spike", "Spectral", "Connectivity", "Complexity", "Custom",
              "Data Editor", "Statistics"]
KINDS = ["block", "form-block", "viewer", "view", "reader", "writer", "datatype"]


def slug(name: str) -> str:
    s = re.sub(r"[^0-9a-zA-Z]+", "_", name).strip("_").lower()
    if not s or s[0].isdigit():
        s = "m_" + s
    return s


def menu_folder(category: str) -> str:
    """Folder under nims/modules/ for a menu: "Preprocess" -> "processor/preprocess", "Data Editor" -> "editor"."""
    return TOP_FOLDERS.get(category) or f"processor/{slug(category)}"


def camel(name: str) -> str:
    return "".join(w[:1].upper() + w[1:] for w in re.split(r"[^0-9a-zA-Z]+", name) if w) or "New"


# --- templates (tokens: __NAME__ __SLUG__ __CLASS__ __CATEGORY__ __EXT__ __PKG__) -----------------------

BLOCK = '''"""Block: __NAME__ — TODO one line on what it does (and where the method comes from)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nims.framework.core.params import param, to_dict
from nims.framework.core.registry import processor
from nims.framework.core.warnings import warn
from nims.framework.datatype import SignalData

BLOCK_NAME = "__NAME__"


@dataclass
class __CLASS__Params:
    gain: float = param(1.0, label="Gain", min=0.0, help="TODO: replace with the real settings")


@processor(BLOCK_NAME, inputs={"in": SignalData}, outputs={"out": SignalData},
           params=__CLASS__Params)
def __SLUG__(p: __CLASS__Params, **inputs) -> SignalData:
    """TODO: shown as the block's help text."""
    x: SignalData = inputs["in"]
    if p.gain == 0:
        warn("Gain 0 makes every channel flat.")   # the block shows a warning but keeps running
    y = np.asarray(x.data, np.float32) * p.gain        # TODO: the real computation
    return x.derive(y, {"op": BLOCK_NAME, **to_dict(p)})   # keeps channels, events, bad marks; adds history
'''

FORM_BLOCK = '''"""Block: __NAME__ — TODO one line on what it does.

Double-click opens the Settings form: `channel` is picked from the channels of the connected input.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nims.framework.core.params import param, to_dict
from nims.framework.core.registry import processor
from nims.framework.datatype import SignalData
from nims.framework.core.pickers import channel_pick

BLOCK_NAME = "__NAME__"
MODES = ["Multiply", "Add"]


@dataclass
class __CLASS__Params:
    channel: str = param("", label="Channel", help="Empty = every channel", pick=channel_pick("in", empty="all"))
    mode: str = param("Multiply", label="Mode", choices=MODES)
    factor: float = param(2.0, label="Factor", show=lambda p: p.mode == "Multiply")
    offset: float = param(0.0, label="Offset (µV)", show=lambda p: p.mode == "Add")


def describe(p: __CLASS__Params):
    """Lines on the block face (instead of every raw value)."""
    what = f"× {p.factor:g}" if p.mode == "Multiply" else f"+ {p.offset:g} µV"
    return [("channel", p.channel or "all"), ("does", what)]


@processor(BLOCK_NAME, inputs={"in": SignalData}, outputs={"out": SignalData}, params=__CLASS__Params,
           window="Settings form", describe=describe)
def __SLUG__(p: __CLASS__Params, **inputs) -> SignalData:
    """TODO: shown as the block's help text."""
    x: SignalData = inputs["in"]
    rows = list(range(x.n_channels))
    if p.channel:
        ids = [str(c) for c in x.channels]
        if p.channel not in ids:
            raise ValueError(f"{BLOCK_NAME}: channel {p.channel} is not in the input.")
        rows = [ids.index(p.channel)]
    y = np.array(x.data, np.float32)
    y[rows] = y[rows] * p.factor if p.mode == "Multiply" else y[rows] + p.offset
    return x.derive(y, {"op": BLOCK_NAME, **to_dict(p)})
'''

VIEWER = '''"""Block with a window: __NAME__ (Processor ▸ __CATEGORY__) — TODO what the window shows.

Inputs  "in"   SignalData
Outputs "out"  TableData, one row per channel (TODO)

The window is __SLUG___window.py next to this file. This file stays Qt-free: the compute runs in the
live worker thread and in For-each runs without a GUI.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from nims.framework.core.params import param, to_dict
from nims.framework.core.registry import viewer
from nims.framework.datatype import SignalData, TableData

BLOCK_NAME = "__NAME__"


@dataclass
class __CLASS__Params:
    channel: str = param("", label="Channel", help="Shown channel (empty = first)", view=True)
    percentile: float = param(99.0, label="Percentile", min=0.0, max=100.0)


@viewer(BLOCK_NAME, inputs={"in": SignalData}, outputs={"out": TableData}, params=__CLASS__Params)
def __SLUG__(p: __CLASS__Params, **inputs) -> TableData:
    """TODO: shown as the block's help text."""
    x: SignalData = inputs["in"]
    level = np.percentile(np.abs(x.data), p.percentile, axis=1) if x.n_samples else np.zeros(x.n_channels)
    step = {"op": BLOCK_NAME, **to_dict(p)}                        # saved files record how the table was made
    return TableData(df=pd.DataFrame({"channel": [str(c) for c in x.channels], "level_uV": level}),
                     source=dict(x.source, name=BLOCK_NAME), history=list(x.history) + [step])
'''

VIEWER_WINDOW = '''"""Window of the __NAME__ block (__SLUG__.py next to this file)."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import QComboBox, QVBoxLayout, QWidget

from nims.framework.gui.windows.base import ViewerWindow
from nims.framework.gui.windows.registry import register_window
from __PKG__.__SLUG__ import BLOCK_NAME


@register_window(BLOCK_NAME)
class __CLASS__Window(ViewerWindow):
    wants_inputs = True
    wants_outputs = True

    def build(self, body: QWidget):
        self.channel = QComboBox()
        self.channel.currentTextChanged.connect(lambda c: self.set_params(channel=c))  # view-only: no recompute
        self.plot = pg.PlotWidget()
        lay = QVBoxLayout(body)
        lay.addWidget(self.channel)
        lay.addWidget(self.plot, 1)

    def on_data(self, result: dict):
        x = (result.get("inputs") or {}).get("in")
        if x is None:
            return
        ids = [str(c) for c in x.channels]
        if [self.channel.itemText(i) for i in range(self.channel.count())] != ids:
            self.channel.blockSignals(True)     # refill without losing the user's choice
            self.channel.clear()
            self.channel.addItems(ids)
            self.channel.blockSignals(False)
        ch = self.params.channel if self.params.channel in ids else (ids[0] if ids else "")
        self.channel.blockSignals(True)
        self.channel.setCurrentText(ch)
        self.channel.blockSignals(False)
        if ch:
            row = ids.index(ch)
            self.plot.clear()
            self.plot.plot(x.t0 + np.arange(x.n_samples) / x.fs, x.data[row])
        self.status(f"{len(ids)} channels")

    def on_channel(self, channel_id):
        """Another linked window selected a channel."""
        if str(channel_id) in [self.channel.itemText(i) for i in range(self.channel.count())]:
            self.channel.setCurrentText(str(channel_id))
'''

VIEW_BLOCK = '''\"\"\"View block: __NAME__.

Shows TODO (what the window shows, in one or two lines).

Input   "in"   SignalData
Output  "out"  the input unchanged (bypass), so the view can sit in the middle of a pipeline.
The widget is __SLUG___window.py next to this file. Right-click a block → View ▸ __NAME__ opens the same
window without adding a block.
\"\"\"
from __future__ import annotations

from nims.framework.core.view_blocks import view_block
from nims.framework.datatype import SignalData

BLOCK_NAME = "__NAME__"

view_block(BLOCK_NAME, SignalData, icon="traces", doc="TODO: shown as the block's help text.")
'''

VIEW_WIDGET = '''\"\"\"Window of the __NAME__ view block (__SLUG__.py next to this file): TODO what it shows.\"\"\"
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import QVBoxLayout, QWidget

from nims.framework.datatype import SignalData
from nims.framework.gui.views.registry import register_view
from nims.modlib.internal.plots.plot_helpers import ChannelPicker, controls_row, fast_plot
from nims.modules.viewer.__SLUG__ import BLOCK_NAME


class __CLASS__View(QWidget):
    def __init__(self, data: SignalData, parent=None):
        super().__init__(parent)
        self.data = data
        self.plot = pg.PlotWidget()
        fast_plot(self.plot)
        self.plot.setLabel("bottom", "Amplitude", units="µV")
        self.plot.setLabel("left", "Count")
        self.picker = ChannelPicker(data, self.show_row, "Channel")
        lay = QVBoxLayout(self)
        lay.addLayout(controls_row(self.picker))
        lay.addWidget(self.plot, 1)
        self.show_row(0)

    def update_data(self, data: SignalData):
        \"\"\"Live update: keep the selected channel.\"\"\"
        self.data = data
        self.show_row(max(self.picker.set_data(data), 0))

    def show_row(self, row: int):
        if row < 0 or row >= self.data.n_channels:
            return
        counts, edges = np.histogram(self.data.data[row], bins=100)    # TODO: the real view
        self.plot.clear()
        self.plot.plot(edges, counts, stepMode="center", fillLevel=0, brush=(30, 136, 229, 80))


@register_view(BLOCK_NAME, order=200)
def open___SLUG__(data: SignalData, title: str, parent) -> QWidget:
    return __CLASS__View(data, parent)
'''

READER = '''"""Reader: __NAME__ (.__EXT__) — TODO describe the format.

Template format: a text file, one column per channel (µV), one row per sample; the first line may be
"fs=<Hz>". Replace `read___SLUG__` with the real parsing.
"""
from __future__ import annotations

import numpy as np

from nims.framework.core.registry import reader
from nims.framework.datatype import SignalData
from nims.modlib.internal.io.reader_common import source_info

DEFAULT_FS = 1000.0


@reader("__NAME__", extensions=["__EXT__"], description="__NAME__ (*.__EXT__)")
def read___SLUG__(path: str) -> SignalData:
    fs = DEFAULT_FS
    with open(path, encoding="utf-8") as fh:
        first = fh.readline().strip()
    skip = 0
    if first.lower().startswith("fs="):
        fs, skip = float(first[3:]), 1
    data = np.loadtxt(path, skiprows=skip, ndmin=2, dtype=np.float32).T   # (channels, samples)
    return SignalData(data=data, fs=fs, channels=list(range(1, data.shape[0] + 1)),
                      source=source_info(path, "__NAME__"), header={"fs_line": skip == 1})
'''

WRITER = '''"""Writer: __NAME__ (.__EXT__) — TODO describe the format (and which reader reads it back)."""
from __future__ import annotations

import numpy as np

from nims.framework.datatype import SignalData
from nims.framework.io.writer_registry import writer


@writer("__NAME__", extension="__EXT__", data_types=(SignalData,), description="__NAME__ (*.__EXT__)",
        options={"decimals": 3})
def write___SLUG__(obj: SignalData, path: str, decimals: int = 3):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(f"fs={obj.fs:g}\\n")
        np.savetxt(fh, np.asarray(obj.data, float).T, fmt=f"%.{int(decimals)}f", delimiter="\\t")
'''

DATATYPE = '''"""__NAME__ data — TODO what one object holds and which block makes it."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .base import DataObject, register_data_type


@register_data_type
@dataclass
class __CLASS__Data(DataObject):
    kind = "__SLUG__"          # unique: the saved .npz files say which type they are
    label = "__NAME__"          # shown in the GUI (ports, details)
    times: np.ndarray = field(default_factory=lambda: np.zeros(0))
    values: np.ndarray = field(default_factory=lambda: np.zeros(0))
    history: list = field(default_factory=list)

    def summary(self) -> dict:
        """Short lines on the block face."""
        return {"type": self.label, "items": len(self.times)}

    def _arrays(self):
        return {"times": self.times, "values": self.values}

    def _meta(self):
        return {"history": self.history}

    @classmethod
    def _from_saved(cls, arrays, meta):
        return cls(times=arrays["times"], values=arrays["values"], history=meta.get("history", []))

    @classmethod
    def example(cls, seed: int = 0) -> "__CLASS__Data":
        """A small typical object: tests/contract checks every data type (and blocks taking it) on it."""
        rng = np.random.default_rng(seed)
        return cls(times=np.sort(rng.uniform(0, 10, 20)), values=rng.normal(size=20), history=[{"op": "example"}])
'''

# --- tests ----------------------------------------------------------------------------------------------
# tests/contract already checks every module (runs on sample data, keeps its input, saves, its window opens
# and follows updates). These tests are only for what the module computes: replace the example numbers.

TEST_HEAD = '''"""__NAME__: what it computes (made by tools/new_module.py). Run: python tests/run_tests.py test___SLUG__

The rules every module keeps are checked in tests/contract; here only known answers.
"""
import os
import tempfile

import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS, READERS
from nims.framework.datatype import SignalData

load_plugins()


def _signal(n_ch=3, n=2000, fs=1000.0):
    rng = np.random.default_rng(0)
    return SignalData(data=rng.normal(0, 10, (n_ch, n)).astype(np.float32), fs=fs,
                      channels=list(range(1, n_ch + 1)))
'''

TEST_BLOCK = '''

def test___SLUG___known_answer():
    spec = PROCESSORS["__NAME__"]
    x = _signal()
    out = spec.run(spec.params_cls(gain=2.0), {"in": x})["out"]
    # TODO: an input whose right answer you know, and that answer
    np.testing.assert_allclose(out.data, x.data * 2.0, rtol=1e-6)
'''

TEST_FORM_BLOCK = '''

def test___SLUG___only_the_chosen_channel_changes():
    spec = PROCESSORS["__NAME__"]
    x = _signal()
    out = spec.run(spec.params_cls(channel="2", factor=3.0), {"in": x})["out"]
    # TODO: an input whose right answer you know, and that answer
    np.testing.assert_allclose(out.data[1], x.data[1] * 3.0, rtol=1e-6)
    np.testing.assert_allclose(out.data[0], x.data[0])
'''

TEST_VIEWER = '''

def test___SLUG___known_answer():
    spec = PROCESSORS["__NAME__"]
    x = _signal()
    x.data[1] = 0.0
    table = spec.run(spec.params_cls(), {"in": x})["out"].df
    # TODO: an input whose right answer you know, and that answer
    assert len(table) == 3 and table["level_uV"].iloc[1] == 0.0
'''

TEST_READER = '''

def test___SLUG___reads():
    path = os.path.join(tempfile.mkdtemp(), "rec.__EXT__")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("fs=500\\n1 2\\n3 4\\n5 6\\n")
    x = READERS["__NAME__"].func(path)
    # TODO: a small real file (or one written here) and what must come out of it
    assert x.fs == 500 and x.data.shape == (2, 3)
    np.testing.assert_allclose(x.data[1], [2, 4, 6])
'''

TEST_WRITER = '''

def test___SLUG___writes():
    from nims.framework.io.writer_registry import WRITERS
    path = WRITERS["__NAME__"].write(_signal(), os.path.join(tempfile.mkdtemp(), "out"))
    # TODO: check what the file holds (or read it back with the matching reader)
    assert path.endswith(".__EXT__") and os.path.getsize(path) > 0
'''

# view blocks and data types compute nothing: tests/contract covers them (a data type through its example())
TESTS = {"block": TEST_BLOCK, "form-block": TEST_FORM_BLOCK, "viewer": TEST_VIEWER, "reader": TEST_READER,
         "writer": TEST_WRITER}


# --- plan / write --------------------------------------------------------------------------------------

def plan(kind: str, name: str, category: str, ext: str) -> list[tuple[str, str]]:
    """[(path relative to the project, text)] for one new module."""
    s = slug(name)
    files: list[tuple[str, str]] = []
    folder = "viewer" if kind == "view" else menu_folder(category)
    if kind in ("block", "form-block"):
        files.append((f"nims/modules/{folder}/{s}.py", BLOCK if kind == "block" else FORM_BLOCK))
        tests = f"tests/modules/{folder}"
    elif kind == "viewer":
        files += [(f"nims/modules/{folder}/{s}.py", VIEWER), (f"nims/modules/{folder}/{s}_window.py", VIEWER_WINDOW)]
        tests = f"tests/modules/{folder}"
    elif kind == "view":
        files += [(f"nims/modules/viewer/{s}.py", VIEW_BLOCK), (f"nims/modules/viewer/{s}_window.py", VIEW_WIDGET)]
    elif kind in ("reader", "writer"):
        folder = kind
        files.append((f"nims/modules/{kind}/{s}.py", READER if kind == "reader" else WRITER))
        tests = "tests/io"
    elif kind == "datatype":
        files.append((f"nims/framework/datatype/{s}.py", DATATYPE))
    else:
        raise ValueError(f"unknown kind {kind!r} (one of {', '.join(KINDS)})")
    if kind in TESTS:   # what the module computes; tests/contract checks the rest by itself
        files.append((f"{tests}/test_{s}.py", TEST_HEAD + TESTS[kind]))
    tokens = {"__NAME__": name, "__SLUG__": s, "__CLASS__": camel(name), "__CATEGORY__": category,
              "__EXT__": ext.lower().lstrip("."), "__PKG__": "nims.modules." + folder.replace("/", ".")}
    out = []
    for path, text in files:
        for k, v in tokens.items():
            text = text.replace(k, v)
        out.append((path, text))
    return out


def name_taken(kind: str, name: str, root: str = ROOT) -> bool:
    """A block / view / reader / writer / data type of this name is already registered (it would be
    replaced silently: the registries are keyed by name)."""
    if root not in sys.path:
        sys.path.insert(0, root)
    from nims.framework.core.registry import PROCESSORS, READERS, load_plugins
    from nims.framework.datatype import DATA_TYPES
    from nims.framework.io.writer_registry import WRITERS
    load_plugins()
    if kind == "datatype":
        return slug(name) in DATA_TYPES
    return name in {"reader": READERS, "writer": WRITERS}.get(kind, PROCESSORS)


def create(kind: str, name: str, category: str = "Filter", ext: str = "", root: str = ROOT) -> list[str]:
    """Write the files of a new module; returns their paths. Refuses when any of them exists, or when
    the name is already in use."""
    if kind in ("reader", "writer") and not ext:
        raise ValueError("a reader / writer needs a file extension (--ext)")
    if name_taken(kind, name, root):
        raise ValueError(f'the name "{name}" is already in use; choose another')
    files = plan(kind, name, category, ext)
    taken = [p for p, _ in files if os.path.exists(os.path.join(root, p))]
    if taken:
        raise FileExistsError("already exists (nothing was written): " + ", ".join(taken))
    for rel, text in files:
        path = os.path.join(root, rel)
        folder = os.path.dirname(path)
        os.makedirs(folder, exist_ok=True)
        init = os.path.join(folder, "__init__.py")
        if rel.startswith("nims/") and not os.path.exists(init):    # new menu folder: make it a package
            with open(init, "w", encoding="utf-8") as fh:
                fh.write(f'"""{category} menu."""\n' if rel.startswith("nims/modules/") else "")
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
    if kind == "datatype":   # data types are imported by name in nims/framework/datatype/__init__.py
        init = os.path.join(root, "nims", "framework", "datatype", "__init__.py")
        with open(init, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(f"from .{slug(name)} import {camel(name)}Data\n")
    return [rel for rel, _ in files]


def _ask(prompt: str, default: str = "") -> str:
    v = input(f"{prompt}{f' [{default}]' if default else ''}: ").strip()
    return v or default


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("kind", nargs="?", choices=KINDS)
    ap.add_argument("name", nargs="?", help='block / format name as users see it, e.g. "Spike Blanking"')
    ap.add_argument("--category", default=None, help="menu of a block, i.e. its folder (default Filter)")
    ap.add_argument("--ext", default="", help="file extension of a reader / writer, e.g. pl2")
    a = ap.parse_args(argv)
    kind = a.kind or _ask(f"Kind ({' / '.join(KINDS)})", "block")
    name = a.name or _ask("Name (as users see it)")
    if not name:
        ap.error("a name is needed")
    category = a.category or (_ask(f"Menu ({' / '.join(CATEGORIES)} or a new one)", "Filter")
                              if kind in ("block", "form-block", "viewer") and a.kind is None else "Filter")
    ext = a.ext or (_ask("File extension (without dot)") if kind in ("reader", "writer") else "")
    try:
        made = create(kind, name, category, ext)
    except (ValueError, FileExistsError) as e:
        print(f"Not created: {e}")
        return 1
    print("Created:")
    for p in made:
        print(f"  {p}")
    print("\nCheck it: python tests/run_tests.py --changed   (tests/contract checks the new module by itself)")
    print("Then edit the TODO lines (docs/DEVELOPING.md explains each template).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
