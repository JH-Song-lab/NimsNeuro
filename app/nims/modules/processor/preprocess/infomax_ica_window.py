"""Editor window of the "Extended Infomax ICA" block (double-click the block, or click a ▾ value on it):
the shared ICA window (nims/modlib/internal/windows/ica_components.py), correlating on every clean sample."""
from __future__ import annotations

from nims.api.gui import register_window
from nims.modlib.internal.preprocess.ica_common import ALL
from nims.modlib.internal.windows.ica_components import IcaComponentsWindow
from nims.modules.processor.preprocess.infomax_ica import BLOCK_NAME


@register_window(BLOCK_NAME)
class InfomaxIcaWindow(IcaComponentsWindow):
    max_fit_samples = ALL
