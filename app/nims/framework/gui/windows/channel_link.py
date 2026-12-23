"""Channel link bus: selecting a channel in one window selects it in every linked window.

(Legacy UItest.channelSelected: clicking a channel updated the single-channel plot, spike scope,
PSD and spectrogram together.)
"""
from __future__ import annotations

from PySide6.QtCore import QObject, Signal


class ChannelBus(QObject):
    # channel id (int/str), sender window (or None)
    channelSelected = Signal(object, object)


channel_bus = ChannelBus()
