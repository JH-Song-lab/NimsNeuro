"""View widgets (one per file) and shared plot helpers.

Each widget here draws one view block (nims/viewers/views/) and registers itself with
`@register_view(block name)` (nims/framework/gui/views/registry.py); the view block's window, and the temporary
View ▸ windows, host it. Shared pieces: plot_helpers.py (plots with scrollbars, channel picker, colours),
spike_plot.py, silhouette_jobs.py; the Spectral analysis reuses spectrogram.py's image helpers.
nims.framework.gui.views.load_views() imports every module here.
"""
