"""Figures: export graphs (never window parts) from viewer and scope windows.

    export_dialog.py   quick export (as shown) + right-click menu hooks
    editor.py          Pro editor: redraw from data with matplotlib (size mm, dpi, fonts, colours)
    extract.py         plot -> data (PlotSpec);  render.py  PlotSpec + FigureStyle -> file
    target.py          name / category / folder (project figures folder, numbered when taken)
    locate.py          where the project is (set by the main window)
"""
from .export_dialog import export_figure_dialog, hook_plot_menus, open_editor, save_figure
from .locate import set_project_source
from .plots import find_plots

__all__ = ["export_figure_dialog", "find_plots", "hook_plot_menus", "open_editor", "save_figure",
           "set_project_source"]
