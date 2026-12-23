"""The Default button of block windows and of the Parameters dialog, on a real canvas."""
from PySide6.QtCore import QPointF

from helpers.qt import close_window, main_window, pump
from nims.framework.core import block_defaults
from nims.framework.gui.dialogs import ParamDialog

FILTER, PSTH = "Frequency filter", "PSTH"


def test_window_default_reaches_new_blocks_only():
    w = main_window()
    old, block = w.add_processor(PSTH, QPointF(0, 0)), w.add_processor(PSTH, QPointF(0, 300))
    block.set_params(type(block.params)(labels="tone"))
    w.flush_history()
    win = w.open_viewer(block)
    button = win.default_button
    button.update_menu()
    assert button.isVisible() and not button.mine_action.isEnabled()
    win.controls["bin_ms"].setValue(25.0)               # still being typed (written after a short wait)
    button.set_action.trigger()
    new = w.add_processor(PSTH, QPointF(0, 600))
    assert (new.params.bin_ms, new.params.labels) == (25.0, "")
    assert old.params == type(old.params)()
    button.update_menu()
    assert button.mine_action.isEnabled()
    w.flush_history()
    button.nims_action.trigger()
    assert (block.params.bin_ms, block.params.labels) == (10.0, "tone") and win.controls["bin_ms"].value() == 10.0
    w.flush_history()
    w.undo()
    assert block.params.bin_ms == 25.0 and win.controls["bin_ms"].value() == 25.0
    button.nims_action.trigger()
    button.set_action.trigger()                         # the original settings as default again
    assert w.add_processor(PSTH, QPointF(0, 900)).params == type(old.params)()
    close_window(w)


def test_a_saved_workspace_does_not_take_the_default():
    w = main_window()
    block = w.add_processor(FILTER, QPointF(0, 0))
    d = block.to_dict()
    block_defaults.save(FILTER, type(block.params)(low=1.0))
    assert type(block).from_dict(d).params.low == 300.0
    block_defaults.save(FILTER, type(block.params)())
    close_window(w)


def test_parameters_dialog():
    w = main_window()
    block = w.add_processor(FILTER, QPointF(0, 0))
    dlg = ParamDialog(block, w)
    dlg.editors["low"].setValue(7.0)
    dlg.default_button.set_action.trigger()
    assert w.add_processor(FILTER, QPointF(0, 300)).params.low == 7.0
    dlg.default_button.nims_action.trigger()
    assert dlg.result_params().low == 300.0 and dlg.editors["low"].value() == 300.0
    dlg.default_button.mine_action.trigger()
    assert dlg.result_params().low == 7.0 and block.params.low == 300.0      # the block gets it with OK
    block_defaults.save(FILTER, type(block.params)())
    assert ParamDialog(w.add_processor("Set start time", QPointF(0, 600)), w).default_button is None
    pump(timeout=0.02)
    close_window(w)


def test_settings_not_run_yet_in_the_clustering_window():
    w = main_window()
    block = w.add_processor("Spike Clustering", QPointF(0, 0))
    win = w.open_viewer(block)
    win.panel.n_clusters.setValue(6)                    # chosen, Run Clustering not pressed
    win.default_button.set_action.trigger()
    assert block.params.n_clusters == 3 and w.add_processor("Spike Clustering", QPointF(0, 300)).params.n_clusters == 6
    win.default_button.nims_action.trigger()
    assert win.panel.n_clusters.value() == 3
    block_defaults.save("Spike Clustering", type(block.params)())
    close_window(w)
