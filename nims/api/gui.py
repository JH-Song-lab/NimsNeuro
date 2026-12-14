"""nims.api.gui: the framework parts a block window or a view widget uses (needs Qt).

    from nims.api.gui import SettingsPlotWindow, register_window, controls_row

A block's window lives next to the block as <block file>_window.py and is imported only when the GUI starts.
Same stability rule as nims.api: names are never renamed or removed, only added.
"""
from __future__ import annotations

# --- windows: bases and registration -----------------------------------------------------------------------
from nims.framework.gui.windows.base import NothingToShow, ViewerWindow
from nims.framework.gui.windows.result_editor_window import ResultEditorWindow
from nims.framework.gui.windows.settings_form_window import SettingsFormWindow
from nims.framework.gui.windows.settings_plot_window import SettingsPlotWindow, controls_row, keep_choice
from nims.framework.gui.windows.registry import register_window
from nims.framework.gui.views.registry import register_view
from nims.framework.gui.windows.channel_link import channel_bus
from nims.framework.gui.windows.time_link import TIME_EVENT, TIME_RECORDING, link_time_axis, time_bus

# --- look and figures --------------------------------------------------------------------------------------
from nims.framework.gui import plot_theme
from nims.framework.gui.plot_theme import channel_color
from nims.framework.gui.figures import export_figure_dialog, hook_plot_menus

# --- editors for parameters and channel maps --------------------------------------------------------------
from nims.framework.gui.widgets.param_editors import (editor_value_equals, make_editor, on_editor_change,
                                                      read_editor, set_editor)
from nims.framework.gui.widgets.pick_widgets import PickControl
from nims.framework.gui.channel_maps import ChannelMapPicker
LayoutPicker = ChannelMapPicker      # name from before channel maps (kept for modules written against it)
from nims.framework.gui.channel_maps.head_outline import outline_items as head_outline_items

# --- code a block runs (the Python block's window approves the code the user reads or writes) ---------------
from nims.framework.core.code_approval import approve as approve_code, is_approved as code_is_approved

__all__ = [
    "ViewerWindow", "NothingToShow", "ResultEditorWindow", "SettingsFormWindow", "SettingsPlotWindow", "controls_row", "keep_choice",
    "register_window", "register_view", "channel_bus", "plot_theme", "channel_color", "export_figure_dialog",
    "hook_plot_menus", "editor_value_equals", "make_editor", "on_editor_change", "read_editor", "set_editor",
    "PickControl", "ChannelMapPicker", "LayoutPicker", "head_outline_items", "link_time_axis", "TIME_RECORDING", "TIME_EVENT", "time_bus",
    "approve_code", "code_is_approved",
]
