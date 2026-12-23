"""Window of this relation block: the shared form with scatter plots (nims/modlib/internal/windows/relation.py)."""
from nims.api.gui import register_window
from nims.modlib.internal.windows.relation import RelationWindow
from nims.modules.statistics.relation.spearman_correlation import BLOCK_NAME

register_window(BLOCK_NAME)(RelationWindow)
