"""Window of this statistics block: the Statistics form shared by every statistics block
(nims/modlib/internal/windows/statistics_form.py)."""
from nims.api.gui import register_window
from nims.modlib.internal.windows.statistics_form import TableFormWindow
from nims.modules.statistics.table_tools.select_columns import BLOCK_NAME

register_window(BLOCK_NAME)(TableFormWindow)
