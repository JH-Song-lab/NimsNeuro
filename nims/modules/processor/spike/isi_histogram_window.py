"""Window of the ISI Histogram block: the spike-train window (settings + plot) it shares with the other spike-train
blocks (nims/modlib/internal/windows/spike_train.py)."""
from nims.framework.gui.windows.registry import register_window
from nims.modlib.internal.windows.spike_train import SpikeTrainWindow
from nims.modules.processor.spike.isi_histogram import BLOCK_NAME

register_window(BLOCK_NAME)(SpikeTrainWindow)
