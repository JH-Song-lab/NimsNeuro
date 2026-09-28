"""Common fields of every per-channel data type (channels, fs, header, source, history)."""
from __future__ import annotations

from dataclasses import dataclass, field

from .base import DataObject, to_jsonable


@dataclass
class ChannelData(DataObject):
    fs: float = 1.0
    channels: list = field(default_factory=list)       # channel ids (usually ints)
    channel_names: list = field(default_factory=list)  # optional human names
    header: dict = field(default_factory=dict)         # recorder/reader header
    source: dict = field(default_factory=dict)         # {"format", "path", "name"}
    history: list = field(default_factory=list)        # processing steps applied

    @property
    def n_channels(self) -> int:
        return len(self.channels)

    def channel_label(self, i: int) -> str:
        name = self.channel_names[i] if i < len(self.channel_names) else ""
        return f"{self.channels[i]}" + (f" ({name})" if name and str(name) != str(self.channels[i]) else "")

    def row_of(self, channel_id) -> int:
        return list(self.channels).index(channel_id)

    def derive(self, data, step: dict | None = None, **changes):
        """Copy with new `data` (and optionally other fields), appending a history step."""
        kw = {f: getattr(self, f) for f in self.__dataclass_fields__}
        kw.update(changes)
        kw["data"] = data
        kw["history"] = list(self.history) + ([step] if step else [])
        return type(self)(**kw)

    def inherit(self) -> dict:
        """Fields a derived data object of another type should carry over."""
        return dict(fs=self.fs, channels=list(self.channels), channel_names=list(self.channel_names),
                    header=self.header, source=self.source, history=list(self.history))

    def _common_meta(self) -> dict:
        return dict(fs=self.fs, channels=list(self.channels), channel_names=list(self.channel_names),
                    header=self.header, source=self.source, history=self.history)

    def _common_details(self) -> dict:
        d = {"name": self.source.get("name", "-"), "path": self.source.get("path", "-"), **self.summary(),
             "channel ids": list(self.channels)}
        if self.channel_names:
            d["channel names"] = list(self.channel_names)
        return d

    def _tail_details(self, d: dict) -> dict:
        if self.history:
            d["history"] = self.history
        if self.header:
            d["header"] = to_jsonable(self.header)
        return d
