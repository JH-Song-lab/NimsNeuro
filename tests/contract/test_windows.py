"""Rules every block window keeps (offscreen Qt), checked on every block that has a window.

Each block is placed on the canvas with sample data on all its inputs, its window is opened, and then the
data upstream changes. The window must show the first data, follow the change (Live mode), and never hit a
drawing error. View windows must take new data in place (keeping the user's channel and zoom).
A block that stops with a ValueError on default settings may show that message instead of a result.
"""
from __future__ import annotations

from PySide6.QtCore import QPointF

from helpers.changed import pick
from helpers.compare import check
from helpers.qt import add_sample, close_window, main_window, pump, set_sample
from helpers.samples import kind_of
from nims.framework.core.registry import PROCESSORS
from nims.framework.gui.windows import window_for

ERROR_COLOUR = "#e53935"


def windowed_blocks() -> list[str]:
    """Every block with a window; on a --changed run those whose block or window changed."""
    return pick(sorted(n for n, s in PROCESSORS.items() if s.window and not s.category.startswith("_")),
                lambda n: {n, PROCESSORS[n].window})


def _status(win) -> tuple[str, bool]:
    return win._status.text(), ERROR_COLOUR in win._status.styleSheet()


def _place(w, name: str, row: int):
    """The block with a sample source on every input; returns (block, sources)."""
    spec = PROCESSORS[name]
    y = 260.0 * row
    block = w.add_processor(name, QPointF(400, y))
    sources = []
    ports = [(p, t) for p, t in spec.fixed_inputs().items()]
    for base, t in spec.variadic().items():
        ports += [(f"{base}1", t), (f"{base}2", t)]
    for base, t in spec.grouped().items():
        ports += [(f"{base}1.1", t), (f"{base}2.1", t)]
    for i, (port, t) in enumerate(ports):
        src = add_sample(w, kind_of(t), QPointF(0, y + 90 * i))
        w.graph.connect(src, "out", block, port)
        sources.append(src)
    return block, sources


def test_every_window_is_registered():
    check([f"{n}: window '{PROCESSORS[n].window}' is not registered (@register_window)"
           for n in windowed_blocks() if window_for(PROCESSORS[n]) is None])


def test_every_window_shows_data_and_follows_upstream_changes():
    problems = []
    w = main_window()
    try:
        for row, name in enumerate(windowed_blocks()):
            if window_for(PROCESSORS[name]) is None:
                continue
            block, sources = _place(w, name, row)
            win = w.open_viewer(block)
            if win is None:
                problems.append(f"{name}: the window did not open")
                continue

            def settled(n):
                text, error = _status(win)
                return win.deliveries >= n or (error and "display error" not in text)

            if not pump(lambda: settled(1), timeout=30):  # returns as soon as it is there; slow blocks on a busy PC
                problems.append(f"{name}: no data after opening ({_status(win)[0]!r})")
            else:
                first = win.deliveries
                for src in sources:
                    set_sample(src, seed=1)
                if first and sources and not pump(lambda: win.deliveries > first, timeout=30):
                    problems.append(f"{name}: did not follow an upstream change ({_status(win)[0]!r})")
            text, error = _status(win)
            if "display error" in text:
                problems.append(f"{name}: {text}")
            if PROCESSORS[name].kind == "view" and getattr(win, "rebuilds", 1) != 1:
                problems.append(f"{name}: the view was rebuilt instead of updated in place (loses zoom / channel)")
            win.close()
            for node in [block, *sources]:
                w.graph.remove_node(node)
            pump(timeout=0.02)
    finally:
        close_window(w)
    check(problems)
