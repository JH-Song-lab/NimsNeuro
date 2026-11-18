"""What a block's window draws, kept next to the block's output table (private: not a block).

A block whose result has to be looked at outputs one table and attaches to it the numbers behind the
picture (raster, curves …), so its window (double-click the block) only draws and never computes:

    return attach_plot(table, PsthView(...))      # in the block
    view = plot_of(outputs["table"])              # in its window (None: nothing attached)

The attachment lives only in memory, next to the table (a saved or copied table is just the table).
Used by PSTH, Coherence, Cross-correlation and the spike-train / STA blocks; their windows derive from
nims/framework/gui/viewers/settings_plot_window.py.
"""
from __future__ import annotations

PLOT_ATTR = "block_plot"


def attach_plot(table, plot):
    """Keep `plot` with the block's output table (in memory only) for the block window; returns the table."""
    setattr(table, PLOT_ATTR, plot)
    return table


def plot_of(table):
    """What the block attached to its output table for its window (None: nothing)."""
    return getattr(table, PLOT_ATTR, None)
