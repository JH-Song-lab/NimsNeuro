"""Window of this group-comparison block: the shared group-comparison form
(nims/modlib/internal/windows/group_compare.py)."""
from nims.api.gui import register_window
from nims.modlib.internal.windows.group_compare import GroupCompareWindow
from nims.modules.statistics.many_groups.repeated_measures_anova import BLOCK_NAME

register_window(BLOCK_NAME)(GroupCompareWindow)
