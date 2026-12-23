"""Editor window of blocks with picked parameters ("Settings form"): every setting of the block, with the
channels / labels / units offered from the block's actual inputs instead of typed.

A block opts in with window="Settings form" (double-click the block, or click a ▾ value on its face).
The form is generated from the params dataclass:
  * plain fields: number boxes, check boxes, drop-downs (as in the parameter dialog);
  * picked fields (param(pick=Pick(...))): drop-down of the input's channels, check list of the labels
    present, Browse… for a file, a small table for a list of times, "Automatic" + number box;
  * conditional fields (param(show=...)) appear only when they apply.
Each change is written to the block at once (Live mode recomputes). The lists are refreshed whenever
the inputs change, keeping what the user ticked / selected. Below the form: what the block produced
(or why it could not).
"""
from __future__ import annotations

import html

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QFormLayout, QGroupBox, QLabel, QScrollArea, QSizePolicy, QVBoxLayout, QWidget

from nims.framework.core import params as P

from nims.framework.gui.widgets.param_editors import editor_value_equals, make_editor, on_editor_change, read_editor, set_editor
from nims.framework.gui.widgets.pick_widgets import PickControl, make_pick_control
from nims.framework.gui.windows.registry import register_window
from nims.framework.gui.windows.result_editor_window import ResultEditorWindow

DEBOUNCE_MS = 350


def _short_summary(obj) -> str:
    try:
        s = obj.summary()
    except Exception:
        return type(obj).__name__
    kind = s.pop("type", type(obj).__name__)
    s.pop("format", None)
    return f"{kind}: " + ", ".join(f"{k} {v}" for k, v in s.items())


@register_window("Settings form")
class SettingsFormWindow(ResultEditorWindow):
    wide_fields: set[str] = set()   # fields whose control spans the whole width (label above it)
    order: list[str] = []           # fields shown first, in this order (the others follow)
    size = (560, 560)

    # UI ----------------------------------------------------------------------------------
    def build(self, body: QWidget):
        self.inputs: dict = {}
        self.has_inputs = False
        fields = P.describe(type(self.params)) if self.params is not None else []
        rank = {n: i for i, n in enumerate(self.order)}
        self.fields = sorted(fields, key=lambda f: rank.get(f.name, len(rank)))
        self.controls: dict[str, QWidget] = {}
        self.labels: dict[str, QLabel] = {}
        self._dirty: set[str] = set()
        self._syncing = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._commit_dirty)
        self.export_button.setVisible(False)
        self.resize(*self.size)

        doc = QLabel(" ".join((self.node.spec.doc or "").split()))
        doc.setTextFormat(Qt.PlainText)          # shown as written (an escaped ' would show up as &#x27;)
        doc.setWordWrap(True)
        doc.setStyleSheet("color:#455a64;")
        doc.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
        self.input_info = QLabel()
        self.input_info.setWordWrap(True)
        self.input_info.setStyleSheet("color:#607d8b;")
        self.input_info.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)

        settings = QGroupBox("Settings")
        self.form = QFormLayout(settings)
        self.form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        for f in self.fields:
            w = self.make_control(f)
            label = QLabel(f.label)
            if f.help:
                label.setToolTip(f.help)
                w.setToolTip(f.help)
            if f.name in self.wide_fields:
                self.form.addRow(label)
                self.form.addRow(w)
            else:
                self.form.addRow(label, w)
            self.controls[f.name], self.labels[f.name] = w, label

        self.result = QLabel()
        self.result.setWordWrap(True)
        self.result.setTextFormat(Qt.RichText)
        self.result.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self._result_style()

        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(8, 2, 8, 8)
        lay.addWidget(doc)
        lay.addWidget(self.input_info)
        lay.addWidget(settings)
        self.add_extra(lay)
        lay.addWidget(QLabel("<b>Result</b>"))
        lay.addWidget(self.result)
        lay.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setWidget(inner)
        outer = QVBoxLayout(body)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

        # parameters changed elsewhere (block face, undo, dialog) → the form follows at once
        self._graph = self.node.graph
        if self._graph is not None:
            self._graph.listeners.append(self._graph_event)
        self.sync()

    def add_extra(self, lay: QVBoxLayout):
        """Hook for subclasses: widgets between the settings and the result."""

    def make_control(self, f: P.ParamField) -> QWidget:
        if f.pick is not None:
            w = make_pick_control(f.pick)
            w.changed.connect(lambda n=f.name: self._finished(n))
            return w
        w = make_editor(f, getattr(self.params, f.name))
        on_editor_change(w, lambda n=f.name: self._typing(n), lambda n=f.name: self._finished(n))
        return w

    # model -> form -------------------------------------------------------------------------
    def sync(self):
        """Show the block's parameters with options from the current inputs (no change signals)."""
        params = self.params
        if params is None or self._syncing:
            return
        self._syncing = True
        try:
            ports = P.connected_ports(self.node)
            for f in self.fields:
                w = self.controls[f.name]
                value = getattr(params, f.name, f.default)
                if isinstance(w, PickControl):
                    w.set_state(value, f.pick.choices(self.inputs, params), self.has_inputs)
                elif f.name not in self._dirty and not editor_value_equals(f, w, value):
                    set_editor(w, value)
                show = f.shown(params, ports)
                self.form.setRowVisible(w, show)
                if f.name in self.wide_fields:
                    self.form.setRowVisible(self.labels[f.name], show)
            self.sync_extra()
        finally:
            self._syncing = False

    def sync_extra(self):
        """Hook for subclasses (called at the end of sync)."""

    def row_visible(self, name: str) -> bool:
        return self.controls[name].isVisibleTo(self)

    def _graph_event(self, event: str, **kw):
        if event in ("node_changed", "link_added", "link_removed") and not self._closed:
            node = kw.get("node")
            if node is self.node or event != "node_changed":
                try:
                    self.sync()
                except RuntimeError:  # widgets already deleted
                    pass

    # form -> model -------------------------------------------------------------------------
    def _typing(self, name: str):
        if self._syncing:
            return
        self._dirty.add(name)
        self._timer.start(DEBOUNCE_MS)

    def _finished(self, name: str):
        if self._syncing:
            return
        self._dirty.add(name)
        self._commit_dirty()

    def _read(self, f: P.ParamField):
        w = self.controls[f.name]
        return w.value() if isinstance(w, PickControl) else read_editor(f, w)

    def _commit_dirty(self):
        self._timer.stop()
        if not self._dirty or self.params is None:
            return
        changes = {}
        for f in self.fields:
            if f.name in self._dirty:
                try:
                    changes[f.name] = self._read(f)
                except (TypeError, ValueError, RuntimeError):
                    pass
        self._dirty.clear()
        changes = {k: v for k, v in changes.items() if v != getattr(self.params, k)}
        if changes:
            self.set_params(**changes)
        self.sync()  # rows that apply, lists that depend on other settings

    def typed_params(self):
        self._commit_dirty()
        return self.params

    def show_params(self):
        self.sync()

    def set_field(self, name: str, value):
        """Set one setting as if chosen in the window (tests / scripts)."""
        f = next(f for f in self.fields if f.name == name)
        if f.pick is not None and f.pick.kind == "many" and isinstance(value, (list, tuple)):
            value = P.Pick.join(value)
        self.set_params(**{name: value})
        self.sync()

    # inputs / result -------------------------------------------------------------------------
    def on_inputs(self, inputs: dict):
        self.inputs = dict(inputs or {})
        self.has_inputs = bool(self.inputs)
        spec = self.node.spec
        lines = []
        for port in spec.fixed_inputs() if spec else {}:
            v = self.inputs.get(port)
            lines.append(f"<b>{html.escape(port)}</b>: " + (html.escape(_short_summary(v)) if v is not None
                                                             else "not connected"))
        self.input_info.setText("<br>".join(lines))
        self.sync()

    def on_outputs(self, outputs: dict):
        self._result_style()
        lines = [f"<b>{html.escape(k)}</b>: {html.escape(_short_summary(v))}" for k, v in outputs.items()
                 if v is not None]
        self.result.setText("<br>".join(lines) or "–")

    def on_error(self, message: str):
        self._result_style(error=True)
        self.result.setText(html.escape(message))

    def _result_style(self, error: bool = False):
        self.result.setStyleSheet("padding:6px; border-radius:4px; " +
                                  ("background:#ffebee; color:#c62828;" if error else "background:#f5f7f8;"))

    def result_text(self) -> str:
        return self.result.text()

    def closeEvent(self, e):
        try:
            if self._graph is not None and self._graph_event in self._graph.listeners:
                self._graph.listeners.remove(self._graph_event)
        except (AttributeError, ValueError):
            pass
        self._commit_dirty()
        super().closeEvent(e)
