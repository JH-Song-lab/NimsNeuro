"""Block details dialog: every field of a block's data (header etc.) as a tree."""
from __future__ import annotations

from PySide6.QtWidgets import QDialog, QDialogButtonBox, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget


def _fill_tree(parent: QTreeWidgetItem, value):
    if isinstance(value, dict):
        for k, v in value.items():
            child = QTreeWidgetItem(parent, [str(k), "" if isinstance(v, (dict, list)) else str(v)])
            _fill_tree(child, v)
    elif isinstance(value, list):
        if all(not isinstance(v, (dict, list)) for v in value):
            parent.setText(1, ", ".join(map(str, value)))
            return
        for i, v in enumerate(value):
            child = QTreeWidgetItem(parent, [f"[{i}]", "" if isinstance(v, (dict, list)) else str(v)])
            _fill_tree(child, v)


class DetailsDialog(QDialog):
    """Full information of a block: summary fields on top-level, header etc. as a tree."""

    def __init__(self, title: str, details: dict, parent=None, extra_widget: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(560, 520)
        lay = QVBoxLayout(self)
        if extra_widget:
            lay.addWidget(extra_widget)
        tree = QTreeWidget()
        tree.setHeaderLabels(["Field", "Value"])
        tree.setColumnWidth(0, 180)
        tree.setAlternatingRowColors(True)
        root = tree.invisibleRootItem()
        for k, v in details.items():
            item = QTreeWidgetItem(root, [str(k), "" if isinstance(v, (dict, list)) else str(v)])
            _fill_tree(item, v)
            if k not in ("header", "history"):
                item.setExpanded(True)
        lay.addWidget(tree)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
