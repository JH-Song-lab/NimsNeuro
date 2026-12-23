"""Editor window of the "FastICA artifact removal" block (double-click the block, or click a ▾ value on it):
the shared ICA window (nims/modlib/internal/windows/ica_components.py), correlating on the block's fitting samples."""
from __future__ import annotations

from nims.api.gui import register_window
from nims.modlib.internal.windows.ica_components import ComponentTable, IcaComponentsWindow, envelope, sparkline  # noqa: F401
from nims.modules.processor.preprocess.ica import BLOCK_NAME, MAX_FIT_SAMPLES


@register_window(BLOCK_NAME)
class IcaWindow(IcaComponentsWindow):
    max_fit_samples = MAX_FIT_SAMPLES
