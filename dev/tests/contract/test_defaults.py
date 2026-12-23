"""Rules every block keeps for "Set as default" / "Load my default" (nims/framework/core/block_defaults.py):

- what belongs to one recording (channels, event labels, files, edits …) is never written to the defaults file, and
  stays as it is in a block that loads a default; every other setting is kept exactly;
- the block's window shows a loaded default at once: its controls read the same as those of a window opened afterwards.
"""
from __future__ import annotations

import dataclasses
import json

from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QAbstractSpinBox, QCheckBox, QComboBox, QLineEdit, QRadioButton, QWidget

from helpers.changed import pick
from helpers.compare import check
from helpers.qt import add_sample, close_window, main_window, pump
from helpers.samples import kind_of
from nims.framework.core import block_defaults
from nims.framework.core import params as P
from nims.framework.core.registry import PROCESSORS
from nims.framework.gui.windows import window_for

MARK = "only-this-recording"
TEXTS = {"code": "out = inputs[0]  # another", "returns": "Table", "formula": "x * 2", "unit": "a.u.",
         "rules_remove": "Heart", "iclabel_remove": "Eye", "threshold": "12.5", "mean_color": "#112233",
         "signals": None}   # None: made below


def blocks() -> list[str]:
    return pick(sorted(n for n, s in PROCESSORS.items() if not s.category.startswith("_")
                       and dataclasses.fields(s.params_cls)), lambda n: {n, PROCESSORS[n].window})


def another(f: P.ParamField, v):
    """A valid value of the setting other than `v`."""
    if f.choices:
        return next(c for c in [*f.choices[1:], *f.choices] if c != v)
    if f.type is bool:
        return not v
    if f.type in (int, float):
        step = 1 if f.type is int else 0.25
        new = v + step
        return f.type(new if f.max is None or new <= f.max else v - step)
    if f.type is dict:
        return {"0": "#123456"}
    if f.name == "signals":
        d = json.loads(v)
        return json.dumps(d + [dict(d[0], id=max(s["id"] for s in d) + 1)])
    return TEXTS.get(f.name) or f"{v} two"


def changed_settings(params):
    return dataclasses.replace(params, **{f.name: another(f, getattr(params, f.name))
                                          for f in P.describe(type(params)) if not f.recording})


def marked(f: P.ParamField):
    """A value of a recording's own parameter that is easy to find in a file."""
    if f.type in (int, float, bool):
        return f.type(1)
    return {list: [MARK], dict: {MARK: 1}}.get(f.type, MARK)


def test_a_default_holds_the_settings_and_nothing_of_the_recording():
    problems = []
    for name in blocks():
        cls = PROCESSORS[name].params_cls
        fields = P.describe(cls)
        own = {f.name: marked(f) for f in fields if f.recording}
        p = dataclasses.replace(changed_settings(cls()), **own)
        block_defaults.save(name, p)
        with open(block_defaults.store_path(), encoding="utf-8") as fh:
            stored = json.load(fh).get(name) or {}
        if MARK in json.dumps(stored) or set(stored) & set(own):
            problems.append(f"{name}: {sorted(set(stored) & set(own))} of the recording were kept")
        new = block_defaults.new_params(name, cls)
        for f in fields:
            want = getattr(cls(), f.name) if f.recording else getattr(p, f.name)
            if getattr(new, f.name) != want:
                problems.append(f"{name}: a new block has {f.name} = {getattr(new, f.name)!r}, not {want!r}")
        other = dataclasses.replace(cls(), **own)
        for loaded in (block_defaults.with_saved(name, other), block_defaults.with_builtin(p)):
            if loaded is not None and any(getattr(loaded, k) != v for k, v in own.items()):
                problems.append(f"{name}: loading a default changed what belongs to the recording")
        if block_defaults.settings(block_defaults.with_builtin(p)) != block_defaults.settings(cls()):
            problems.append(f"{name}: Load NIMS default does not give the original settings")
        block_defaults.save(name, cls())
    check(problems)
    assert not json.load(open(block_defaults.store_path(), encoding="utf-8")), "NIMS defaults were kept as the user's own"


def in_layout(layout, w) -> bool:
    return layout.indexOf(w) >= 0 or any(in_layout(layout.itemAt(i).layout(), w) for i in range(layout.count())
                                         if layout.itemAt(i).layout() is not None)


def controls(win) -> list[tuple]:
    """What every box of the window that can be used reads."""
    out = []
    for w in win.body.findChildren(QWidget):
        if not w.isEnabled() or (w.parentWidget().layout() is not None and not in_layout(w.parentWidget().layout(), w)):
            continue                                  # off, or already replaced and waiting to be deleted
        if isinstance(w, QComboBox):
            out.append(("list", w.currentText()))
        elif isinstance(w, QAbstractSpinBox):
            out.append(("number", w.text()))
        elif isinstance(w, (QCheckBox, QRadioButton)):
            out.append((w.text(), w.isChecked()))
        elif isinstance(w, QLineEdit) and not isinstance(w.parent(), (QAbstractSpinBox, QComboBox)):
            out.append(("text", w.text()))
    return sorted(out, key=str)


def test_windows_show_a_loaded_default():
    problems = []
    w = main_window()
    names = [n for n in blocks() if window_for(PROCESSORS[n]) is not None
             and block_defaults.has_settings(PROCESSORS[n].params_cls())]
    try:
        for row, name in enumerate(names):
            spec = PROCESSORS[name]
            block = w.add_processor(name, QPointF(400, 260 * row))
            ports = list(spec.fixed_inputs().items()) + [(f"{b}1", t) for b, t in spec.variadic().items()]
            sources = [add_sample(w, kind_of(t), QPointF(0, 260 * row + 90 * i)) for i, (_, t) in enumerate(ports)]
            for src, (port, _) in zip(sources, ports):
                w.graph.connect(src, "out", block, port)
            wanted = changed_settings(block.params)
            block_defaults.save(name, wanted)
            win = w.open_viewer(block)
            for when in ("before data", "with data"):
                if when == "with data":
                    pump(lambda: win.deliveries or "#e53935" in win._status.styleSheet(), 30)
                    win.default_button.nims_action.trigger()
                    if block_defaults.settings(block.params) != block_defaults.settings(spec.params_cls()):
                        problems.append(f"{name}: Load NIMS default did not reach the block")
                win.default_button.mine_action.trigger()
                if block_defaults.settings(block.params) != block_defaults.settings(wanted):
                    problems.append(f"{name}: Load my default did not reach the block ({when})")
                shown = controls(win)
                fresh = type(win)(block, w.live, w)
                if when == "with data" and win.deliveries:
                    pump(lambda: fresh.deliveries or "#e53935" in fresh._status.styleSheet(), 30)
                    if fresh.deliveries:
                        pump(timeout=0.1)
                        shown = controls(win)
                differ = set(map(str, controls(fresh))) ^ set(map(str, shown))
                if differ:
                    problems.append(f"{name} ({when}): the window does not show the loaded default: {sorted(differ)[:6]}")
                fresh.close()
            win.close()
            block_defaults.save(name, spec.params_cls())
            for node in [block, *sources]:
                w.graph.remove_node(node)
            pump(timeout=0.02)
    finally:
        close_window(w)
    check(problems)
