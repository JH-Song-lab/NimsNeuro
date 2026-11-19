"""Window of the Table view block: the table widget (nims/modlib/internal/plots/table_widget.py) — read,
search, filter and summarise a result table."""
from __future__ import annotations

from nims.framework.datatype import TableData
from nims.framework.gui.views.registry import register_view
from nims.modlib.internal.plots.table_widget import TableScope
from nims.modules.viewer.table_view import BLOCK_NAME


@register_view(BLOCK_NAME, order=10)
def open_table(data: TableData, title: str, parent):
    return TableScope(data, parent)
