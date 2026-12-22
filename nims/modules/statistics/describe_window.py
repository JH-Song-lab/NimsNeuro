"""Window of the Describe block: the shared form with one graph per value (nims/modlib/internal/windows/relation.py)."""
from nims.api.gui import register_window
from nims.modlib.internal.windows.relation import DescribeWindow
from nims.modules.statistics.describe import BLOCK_NAME

register_window(BLOCK_NAME)(DescribeWindow)
