"""Code window of the "Python" block (double-click the block, or "Edit…" on it).

A code editor with line numbers (monospace; Tab = 4 spaces, Enter keeps the indentation), the list of
inputs (`x`, `inputs[i]`) with what they hold, and the result or the error — the line that failed is
highlighted. The code is written to the block with "Run" (Ctrl+Enter) or when the window closes, not
on every key press (half-typed code would fail). Examples ▾ replaces the code with a template.
After a successful run the block's output port takes the type of the result (`returns`, view-only).
"""
from __future__ import annotations

import html
import re

from PySide6.QtCore import QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFontDatabase, QPainter, QTextCursor, QTextFormat
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QMenu, QPlainTextEdit, QPushButton, QSplitter, QTextEdit,
                               QToolButton, QVBoxLayout, QWidget)

from nims.api import DataObject
from nims.api.gui import ResultEditorWindow, approve_code, code_is_approved, register_window
from nims.modules.processor.custom.python_block import DEFAULT_CODE, EXAMPLES, RETURN_TYPES


ERROR_LINE = QColor("#ffcdd2")
_LINE = re.compile(r"line (\d+)")


class _LineNumbers(QWidget):
    def __init__(self, editor):
        super().__init__(editor)
        self.editor = editor

    def sizeHint(self):
        return QSize(self.editor.number_width(), 0)

    def paintEvent(self, event):
        self.editor.paint_numbers(event)


class CodeEditor(QPlainTextEdit):
    """Plain-text code editor with line numbers."""
    runRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        font = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        font.setPointSizeF(max(font.pointSizeF(), 10.0))
        self.setFont(font)
        self.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.setTabStopDistance(4 * self.fontMetrics().horizontalAdvance(" "))
        self.numbers = _LineNumbers(self)
        self.blockCountChanged.connect(self._update_width)
        self.updateRequest.connect(self._update_numbers)
        self._update_width()

    def number_width(self) -> int:
        digits = max(2, len(str(max(1, self.blockCount()))))
        return 12 + self.fontMetrics().horizontalAdvance("9") * digits

    def _update_width(self, *_):
        self.setViewportMargins(self.number_width(), 0, 0, 0)

    def _update_numbers(self, rect, dy):
        if dy:
            self.numbers.scroll(0, dy)
        else:
            self.numbers.update(0, rect.y(), self.numbers.width(), rect.height())

    def resizeEvent(self, e):
        super().resizeEvent(e)
        cr = self.contentsRect()
        self.numbers.setGeometry(QRect(cr.left(), cr.top(), self.number_width(), cr.height()))

    def paint_numbers(self, event):
        p = QPainter(self.numbers)
        p.fillRect(event.rect(), QColor("#eceff1"))
        p.setPen(QColor("#90a4ae"))
        block = self.firstVisibleBlock()
        top = round(self.blockBoundingGeometry(block).translated(self.contentOffset()).top())
        bottom = top + round(self.blockBoundingRect(block).height())
        h = self.fontMetrics().height()
        while block.isValid() and top <= event.rect().bottom():
            if block.isVisible() and bottom >= event.rect().top():
                p.drawText(0, top, self.numbers.width() - 5, h, Qt.AlignRight, str(block.blockNumber() + 1))
            block = block.next()
            top = bottom
            bottom = top + round(self.blockBoundingRect(block).height())
        p.end()

    def keyPressEvent(self, e):
        if self.isReadOnly():   # code not approved yet: no key may change it (insertPlainText ignores read-only)
            if not (e.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Tab)):
                super().keyPressEvent(e)   # moving and selecting still work
            return
        if e.key() in (Qt.Key_Return, Qt.Key_Enter):
            if e.modifiers() & Qt.ControlModifier:
                self.runRequested.emit()
                return
            line = self.textCursor().block().text()
            indent = line[:len(line) - len(line.lstrip(" "))]
            if line.rstrip().endswith(":"):
                indent += "    "
            self.insertPlainText("\n" + indent)
            return
        if e.key() == Qt.Key_Tab and not self.textCursor().hasSelection():
            self.insertPlainText("    ")
            return
        super().keyPressEvent(e)

    def highlight_line(self, line: int | None):
        """Mark one line (1-based) as the error line; None clears the mark."""
        if line is None or not 1 <= line <= self.blockCount():
            self.setExtraSelections([])
            return
        sel = QTextEdit.ExtraSelection()
        sel.format.setBackground(ERROR_LINE)
        sel.format.setProperty(QTextFormat.FullWidthSelection, True)
        sel.cursor = QTextCursor(self.document().findBlockByNumber(line - 1))
        self.setExtraSelections([sel])


@register_window("Python block")
class PythonBlockWindow(ResultEditorWindow):
    def build(self, body: QWidget):
        self.resize(950, 680)
        self.inputs_label = QLabel()
        self.inputs_label.setWordWrap(True)
        self.inputs_label.setTextFormat(Qt.RichText)
        self.editor = CodeEditor()
        self.editor.setPlainText(self.params.code)
        self._loaded = self.params.code
        self.editor.textChanged.connect(self._edited)
        self.editor.runRequested.connect(self.run)
        self.run_btn = QPushButton("▶ Run  (Ctrl+Enter)")
        self.run_btn.setToolTip("Write the code to the block and run it")
        self.run_btn.clicked.connect(self.run)
        revert = QPushButton("Revert")
        revert.setToolTip("Throw away the changes since the last Run")
        revert.clicked.connect(self.revert)
        examples = QToolButton()
        examples.setText("Examples ▾")
        examples.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(examples)
        for title, code in [("Default", DEFAULT_CODE)] + EXAMPLES:
            menu.addAction(title, lambda c=code: self.editor.setPlainText(c))
        examples.setMenu(menu)
        self.examples_btn = examples
        # code this PC's user has not approved (someone else's workspace): shown read-only until approved
        self.approve_box = QWidget()
        ab = QHBoxLayout(self.approve_box)
        ab.setContentsMargins(8, 6, 8, 6)
        self.approve_box.setStyleSheet("background:#fff3e0; border:1px solid #ffb74d; border-radius:4px;")
        note = QLabel("<b>This code has not been approved on this PC.</b> It may come from someone else's workspace "
                      "and would run with full access to your files. Read it, then approve it to run it.")
        note.setWordWrap(True)
        note.setStyleSheet("border:none;")
        self.approve_btn = QPushButton("Approve and run")
        self.approve_btn.clicked.connect(self.approve)
        ab.addWidget(note, 1)
        ab.addWidget(self.approve_btn)
        self.dirty_label = QLabel()
        self.dirty_label.setStyleSheet("color:#e65100;")
        buttons = QHBoxLayout()
        for w in (self.run_btn, revert, examples):
            buttons.addWidget(w)
        buttons.addWidget(self.dirty_label, 1)
        self.result = QLabel()
        self.result.setWordWrap(True)
        self.result.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.result.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.result.setMinimumHeight(60)
        warning = QLabel("The code runs inside NimsNeuro with full Python access — only use code you trust.")
        warning.setStyleSheet("color:#90a4ae; font-size:8pt;")

        top = QWidget()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.addWidget(self.approve_box)
        tl.addWidget(self.inputs_label)
        tl.addWidget(self.editor, 1)
        tl.addLayout(buttons)
        split = QSplitter(Qt.Vertical)
        split.addWidget(top)
        split.addWidget(self.result)
        split.setStretchFactor(0, 1)
        split.setSizes([520, 120])
        lay = QVBoxLayout(body)
        lay.setContentsMargins(8, 4, 8, 8)
        lay.addWidget(split, 1)
        lay.addWidget(warning)
        self._edited()
        self._show_approval()

    # approval (nims/framework/core/code_approval.py) ------------------------------------------------
    @property
    def approved(self) -> bool:
        return code_is_approved(self.params.code)

    def _show_approval(self):
        """Not approved: read-only, nothing to run or replace, the note with its button on top."""
        ok = self.approved
        self.approve_box.setVisible(not ok)
        self.editor.setReadOnly(not ok)
        for w in (self.run_btn, self.examples_btn):
            w.setEnabled(ok)

    def approve(self):
        """The user read the code and approves it: it runs from now on (this code, on this PC)."""
        approve_code(self.params.code, what=self.node.title)
        self._show_approval()
        self.refresh()

    # editing --------------------------------------------------------------------------------
    @property
    def dirty(self) -> bool:
        return self.editor.toPlainText() != self.params.code

    def _edited(self):
        self.dirty_label.setText("changes not run yet — press Run (Ctrl+Enter)" if self.dirty else "")

    def run(self):
        if not self.approved and (not self.dirty or self.editor.isReadOnly()):
            return   # only "Approve and run" runs code that is not approved
        self.editor.highlight_line(None)
        if self.dirty:
            self._loaded = self.editor.toPlainText()
            approve_code(self._loaded, what=self.node.title)   # the user wrote it here: their own code
            self.set_params(code=self._loaded)
        else:
            self.refresh()  # same code: run again (e.g. it reads a file)
        self.result.setStyleSheet("color:#607d8b;")
        self.result.setText("running…")
        self._edited()

    def revert(self):
        self.editor.setPlainText(self.params.code)

    def set_code(self, code: str):
        """Type code and run it (tests / scripts)."""
        self.editor.setPlainText(code)
        self.run()

    # data -------------------------------------------------------------------------------------
    def on_inputs(self, inputs: dict):
        ports = sorted((k for k in inputs if k.startswith("in")), key=lambda k: int(k[2:] or 0))
        if not ports:
            self.inputs_label.setText("<i>No inputs connected</i> — <code>x</code> is None, "
                                      "<code>inputs</code> is empty.")
        else:
            rows = []
            for i, port in enumerate(ports):
                v = inputs[port]
                name = "x = inputs[0]" if i == 0 else f"inputs[{i}]"
                rows.append(f"<code>{name}</code> ({port}): {html.escape(_describe(v))}")
            self.inputs_label.setText("<br>".join(rows))
        self._sync_code()

    def typed_params(self):
        if self.dirty and not self.editor.isReadOnly():
            self.run()                    # code not run yet: as with Run
        return self.params

    def show_params(self):
        self._sync_code()

    def _sync_code(self):
        """The code changed elsewhere (undo, another window): show it unless the user is editing."""
        if self.params.code != self._loaded:
            if self.editor.toPlainText() == self._loaded:
                self.editor.setPlainText(self.params.code)
            self._loaded = self.params.code
            self._show_approval()

    def on_outputs(self, outputs: dict):
        out = outputs.get("out")
        self.editor.highlight_line(None)
        self.result.setStyleSheet("color:#2e7d32;")
        self.result.setText(f"✓ Result: {_describe(out)}")
        label = getattr(out, "label", None)
        if label in RETURN_TYPES and label != self.params.returns:
            self.set_params(returns=label)  # output port type (view-only: nothing recomputes)

    def on_error(self, message: str):
        self.result.setStyleSheet("color:#c62828;")
        self.result.setText(message)
        m = _LINE.search(message) if "Python block" in message else None
        self.editor.highlight_line(int(m.group(1)) if m else None)

    def closeEvent(self, e):
        if getattr(self, "editor", None) is not None and self.dirty and not self.editor.isReadOnly():
            approve_code(self.editor.toPlainText(), what=self.node.title)   # written by the user here
            self.set_params(code=self.editor.toPlainText())
        super().closeEvent(e)


def _describe(v) -> str:
    if not isinstance(v, DataObject):
        return type(v).__name__
    s = v.summary() or {}
    parts = [f"{k} {val}" for k, val in s.items() if k != "type"][:4]
    return f"{getattr(v, 'label', type(v).__name__)} — " + ", ".join(parts)
