"""View blocks (Qt-free definitions): display-only blocks of the "Viewer" category, one per file.

A view block shows one kind of data in a window and produces no result of its own. Its only output,
"out", is the input passed through unchanged (a bypass), so a view block can sit in the middle of a
pipeline without changing anything below it. View blocks never edit data: blocks that change data
by hand (Artifact rejection, Spike Curation, ...) are processing blocks with a window.

Adding a view block = two files in nims/modules/viewer/, the block and its widget:

    # nims/modules/viewer/isi_view.py
    BLOCK_NAME = "ISI view"
    view_block(BLOCK_NAME, SpikeData, icon="bars",
           doc="Inter-spike interval histogram of one channel.")

    # nims/modules/viewer/isi_view_window.py
    @register_view(BLOCK_NAME)
    def open_isi_view(data, title, parent) -> QWidget: ...

The same view also opens as a temporary window (right-click a block → View ▸) on any output whose
data type the view block's input accepts; nothing is added to the canvas then.
"""
from __future__ import annotations

from nims.framework.core.registry import PROCESSORS, view

VIEW_CATEGORY = "Viewer"
VIEW_INPUT = "in"


def _pass_through(p, **inputs):
    """A view block's output is its input, unchanged."""
    return inputs[VIEW_INPUT]


def view_block(name: str, data_type: type, icon: str = "", doc: str = ""):
    """Register a display-only block: input "in" of `data_type`, bypass output "out" (the same data). `icon`:
    the picture on its canvas monitor."""
    view(name, inputs={VIEW_INPUT: data_type}, outputs={"out": data_type}, icon=icon, doc=doc)(_pass_through)
    return PROCESSORS[name]


def is_view_block(spec) -> bool:
    """A display-only block (category "Viewer"): listed in the Viewer menu and under View ▸."""
    return spec is not None and spec.kind == "view"


def view_input_type(spec) -> type | None:
    """Data type a view block shows: the type of its "in" input (None for other blocks)."""
    if not is_view_block(spec):
        return None
    return spec.fixed_inputs().get(VIEW_INPUT)
