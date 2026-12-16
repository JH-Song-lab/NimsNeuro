"""Inline parameter editors shown under a processor / viewer block (no dialog needed).

Typing updates the block's parameters after a short pause (DEBOUNCE_MS) or when the editor loses
focus / Enter is pressed; the live controller then recomputes open windows downstream.
Parameters changed elsewhere (dialog, viewer window, file load) are pulled back in by `sync()`
without emitting change signals, so there is no feedback loop.

Long parameter lists show the first MAX_ROWS rows plus a "▾ n more" expander.
Hidden parameters are left out. Conditional ones (param(show=...)) appear / disappear live when the
parameter they depend on (or a connection) changes; the expander counts only the rows that apply.
Picked parameters (param(pick=...)) show their current choice on a button that opens the editor window
(or a file dialog for files). Blocks with an editor window and a describe function (Channel /
Time editor) show their summary lines ("out1: 0–10 s") and an "Edit…" button instead.
"""
from __future__ import annotations

import dataclasses

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFontMetricsF
from PySide6.QtWidgets import (QGraphicsProxyWidget, QGridLayout, QLabel, QPushButton, QSizePolicy, QToolButton,
                               QWidget)

from nims.framework.core import params as P

from ...widgets.param_editors import editor_value_equals, make_editor, on_editor_change, read_editor, set_editor

STYLE = """
QWidget#ParamPanel { background: rgba(255,255,255,235); border: 1px solid #cfd8dc; border-radius: 4px; }
QLabel { color: #546e7a; font-size: 7.5pt; background: transparent; }
QSpinBox, QDoubleSpinBox, QLineEdit, QComboBox {
    font-size: 7.5pt; padding: 0px 2px; min-height: 15px; max-height: 17px;
    border: 1px solid #cfd8dc; border-radius: 2px; background: white; color: #263238; }
QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus, QComboBox:focus { border: 1px solid #1e88e5; }
QComboBox QAbstractItemView { font-size: 7.5pt; background: white; color: #263238; border: 1px solid #cfd8dc;
    selection-background-color: #1e88e5; selection-color: white; outline: 0; }
QCheckBox { background: transparent; }
QCheckBox::indicator { width: 11px; height: 11px; border: 1px solid #78909c; border-radius: 2px; background: white; }
QCheckBox::indicator:checked { background: #1e88e5; border: 1px solid #1565c0; }
QCheckBox::indicator:focus { border: 1px solid #1e88e5; }
QToolButton { font-size: 7pt; color: #1e88e5; border: none; background: transparent; padding: 0px; }
QLabel#Summary { color: #37474f; }
QPushButton#Edit { font-size: 7.5pt; padding: 1px 8px; border: 1px solid #90caf9; border-radius: 3px;
    background: #e3f2fd; color: #1565c0; }
QPushButton#Edit:hover { background: #bbdefb; }
QPushButton#Pick { font-size: 7.5pt; padding: 0px 3px; min-height: 15px; max-height: 17px; text-align: left;
    border: 1px solid #cfd8dc; border-radius: 2px; background: #f7fbff; color: #1565c0; }
QPushButton#Pick:hover { border: 1px solid #1e88e5; background: #e3f2fd; }
QPushButton#Pick:focus { border: 1px solid #1e88e5; }
"""
MAX_SUMMARY = 8


class ParamPanel(QWidget):
    MAX_ROWS = 4
    DEBOUNCE_MS = 300
    LABEL_W = 78
    EDITOR_W = 84

    def __init__(self, node, on_resized=None, can_commit=None, on_edit=None, parent=None):
        super().__init__(parent)
        self.setObjectName("ParamPanel")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(STYLE)
        self.node = node
        self.params_cls = type(node.params)
        self.fields = [f for f in P.describe(self.params_cls) if not f.hidden] if node.params is not None else []
        spec = node.spec
        self.has_summary = bool(spec is not None and spec.describe_fn is not None)
        self.editors: dict[str, QWidget] = {}
        self.labels: dict[str, QLabel] = {}
        self.expanded = False
        self._visible: tuple[str, ...] | None = None
        self._on_resized = on_resized or (lambda: None)
        self._can_commit = can_commit or (lambda: True)
        self._dirty: set[str] = set()
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.commit)

        grid = QGridLayout(self)
        grid.setContentsMargins(5, 3, 5, 3)
        grid.setHorizontalSpacing(5)
        grid.setVerticalSpacing(2)
        label_font = self.font()
        label_font.setPointSizeF(7.5)
        fm = QFontMetricsF(label_font)
        for i, f in enumerate(self.fields):
            lab = QLabel(fm.elidedText(f.label, Qt.ElideRight, self.LABEL_W))
            lab.setToolTip(f"{f.label}" + (f"\n{f.help}" if f.help else ""))
            w = make_editor(f, getattr(node.params, f.name), compact=True,
                            on_pick=(lambda: on_edit()) if on_edit else None)
            w.setFixedWidth(self.EDITOR_W)
            w.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            w.setFocusPolicy(Qt.StrongFocus)
            on_editor_change(w, lambda n=f.name: self._typing(n), lambda n=f.name: self._finished(n))
            grid.addWidget(lab, i, 0, Qt.AlignLeft | Qt.AlignVCenter)
            grid.addWidget(w, i, 1, Qt.AlignLeft | Qt.AlignVCenter)
            self.editors[f.name], self.labels[f.name] = w, lab
        self.more = QToolButton()
        self.more.setCursor(Qt.PointingHandCursor)
        self.more.clicked.connect(self.toggle_expanded)
        grid.addWidget(self.more, len(self.fields), 0, 1, 2, Qt.AlignLeft)
        self.summary = self.edit_button = None
        if self.has_summary:
            self.summary = QLabel()
            self.summary.setObjectName("Summary")
            self.summary.setTextFormat(Qt.RichText)
            grid.addWidget(self.summary, len(self.fields) + 1, 0, 1, 2, Qt.AlignLeft)
            self.edit_button = QPushButton("Edit…")
            self.edit_button.setObjectName("Edit")
            self.edit_button.setCursor(Qt.PointingHandCursor)
            self.edit_button.setToolTip("Open the editor (or double-click the block)")
            self.edit_button.clicked.connect(lambda: on_edit() if on_edit else None)
            grid.addWidget(self.edit_button, len(self.fields) + 2, 0, 1, 2, Qt.AlignLeft)
            self._update_summary()
        self._apply_visibility()

    def _update_summary(self):
        if self.summary is None:
            return
        import html
        lines = self.node.spec.describe(self.node.params) if self.node.spec else []
        shown = lines[:MAX_SUMMARY]
        rows = [f"<b>{html.escape(k)}</b>&nbsp; {html.escape(v)}" if v else html.escape(k) for k, v in shown]
        if len(lines) > MAX_SUMMARY:
            rows.append(f"… {len(lines) - MAX_SUMMARY} more")
        text = "<br>".join(rows) or "–"
        if text != self.summary.text():
            self.summary.setText(text)
            self.layout().activate()
            self.adjustSize()

    # conditional rows / expander ------------------------------------------------------
    def visible_fields(self) -> list:
        """Fields that apply to the current parameters (and connections)."""
        params = self.node.params
        if params is None:
            return list(self.fields)
        ports = P.connected_ports(self.node)
        return [f for f in self.fields if f.shown(params, ports)]

    @property
    def hidden_count(self) -> int:
        return max(0, len(self.visible_fields()) - self.MAX_ROWS)

    def set_expanded(self, on: bool):
        if self.expanded != on:
            self.expanded = on
            self._apply_visibility()

    def toggle_expanded(self):
        self.expanded = not self.expanded
        self._apply_visibility()
        self._on_resized()

    def _apply_visibility(self):
        visible = self.visible_fields()
        self._visible = tuple(f.name for f in visible)
        rank = {f.name: i for i, f in enumerate(visible)}
        for f in self.fields:
            show = f.name in rank and (self.expanded or rank[f.name] < self.MAX_ROWS)
            self.editors[f.name].setVisible(show)
            self.labels[f.name].setVisible(show)
        n = max(0, len(visible) - self.MAX_ROWS)
        self.more.setVisible(n > 0)
        self.more.setText("▴ fewer" if self.expanded else f"▾ {n} more")
        self.layout().activate()
        self.adjustSize()

    # model -> editors -------------------------------------------------------------
    def sync(self):
        """Show the node's current parameters (fields being typed are left alone)."""
        params = self.node.params
        if params is None:
            return
        self._update_summary()
        if tuple(f.name for f in self.visible_fields()) != self._visible:
            self._apply_visibility()  # rows that apply changed (the block re-lays out after sync)
        for f in self.fields:
            if f.name in self._dirty:
                continue
            w = self.editors[f.name]
            value = getattr(params, f.name, f.default)
            if not editor_value_equals(f, w, value):
                set_editor(w, value)

    # editors -> model -------------------------------------------------------------
    def _typing(self, name: str):
        self._dirty.add(name)
        self._timer.start(self.DEBOUNCE_MS)

    def _finished(self, name: str):
        w = self.editors[name]
        f = next(f for f in self.fields if f.name == name)
        if name not in self._dirty and editor_value_equals(f, w, getattr(self.node.params, name, None)):
            return
        self._dirty.add(name)
        self.commit()

    @property
    def pending(self) -> bool:
        return bool(self._dirty)

    def commit(self):
        """Write typed values into the node's parameters (one set_params for all changes)."""
        self._timer.stop()
        if not self._dirty:
            return
        node = self.node
        if node.params is None or node.graph is None or type(node.params) is not self.params_cls:
            self._dirty.clear()
            return
        if not self._can_commit():  # e.g. a Run is in progress: try again shortly
            self._timer.start(500)
            return
        changes = {}
        for f in self.fields:
            if f.name in self._dirty:
                try:
                    changes[f.name] = read_editor(f, self.editors[f.name])
                except (TypeError, ValueError):
                    pass
        self._dirty.clear()
        new = dataclasses.replace(node.params, **changes)
        if new != node.params:
            node.set_params(new)
        else:
            self.sync()


class ParamProxy(QGraphicsProxyWidget):
    """Hosts a ParamPanel as a child of a block item."""

    def __init__(self, panel: ParamPanel, parent_item):
        super().__init__(parent_item)
        self.setWidget(panel)
        self.setZValue(3)
        self.setFlag(QGraphicsProxyWidget.ItemIsFocusable, True)

    @property
    def panel(self) -> ParamPanel:
        return self.widget()

    def mouseDoubleClickEvent(self, e):
        """A double-click on the panel's background or a label opens the block like a double-click on the block
        (its window / settings); inside an editor it stays with the editor (e.g. selecting a word)."""
        at = self.widget().childAt(e.pos().toPoint())
        if at is None or isinstance(at, QLabel):
            opener = getattr(self.parentItem(), "_open_editor", None)
            if opener is not None:
                opener()
                e.accept()
                return
        super().mouseDoubleClickEvent(e)
