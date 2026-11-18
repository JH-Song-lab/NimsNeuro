"""Spike blocks that work on sorted spikes after the three sorting steps (detection → clustering → curation,
nims/viewers/): keep units by their curation label (Unit Filter), firing rate over time, ISI histogram,
auto- / cross-correlograms, spike-triggered average of a signal.

The four analysis blocks each output one table (one row per unit by default, or the long table per bin /
lag / sample) and draw their result in their own window next to their settings (double-click the block:
nims/framework/gui/viewers/spike_train_window.py, spike_triggered_average_window.py).
"""
