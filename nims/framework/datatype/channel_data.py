"""Common fields of every per-channel data type (channels, fs, header, source, history, electrodes).

electrodes: what the recording file says about each channel's electrode, by channel id (as text):
    {"3": {"x": 0.0, "y": 40.0, "z": ..., "frame": "probe", "location": "CA1", "group": "shank0",
           "impedance": 452000.0, "impedance_phase": -71.2, "type": "EEG", "unit": "uV"}}
Every key is optional (only what the file has). x / y / z are positions: frame "probe" = µm on the probe (y up),
frame "head" = mm in the head's coordinate frame (scalp EEG montages). impedance in ohms (phase in degrees) at the
recorder's test frequency. The dict follows the data through every block; a block that gives channels new ids
moves the entries to the new ids (renumber_electrodes) or drops them (e.g. ICA components are no electrodes).

recording: what the file says about the recording as a whole (only what it has), shown in Details:
    {"start": "2022-10-12T12:16:56+02:00",            when it started (wall clock, ISO 8601)
     "subject": {"id", "species", "sex", "age", "birthday", "weight", "genotype", "description", …},
     "filters": {"highpass_hz", "lowpass_hz", "notch_hz", "dsp_cutoff_hz", "description"},  the recorder's filters
     "device": {"name", "manufacturer", "description"},
     "session": {"description", "id", "experimenter", "institution", "lab", "experiment"}}
It follows the data through every block (derive, inherit) and is saved with it. Personal names of a patient
(EDF / MNE subject_info first / last name) are not read.

unit: what the values are in — "µV" (every voltage is read as µV), or e.g. "a.u." (Whitening, ICA components), "rad"
(a phase), "µV²/Hz" (a power spectrum; power_unit). channel_units: channels whose unit is not `unit`, by channel id
(as text), e.g. {"33": "V", "34": "g"} for the auxiliary inputs of a recording; like electrodes it follows the
channels through every block (renumber_units for new ids). unit_of(channel) is the one to use. Both are saved with
the data; data saved before units existed is µV.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .base import DataObject, to_jsonable

MICROVOLT = "µV"
# a voltage unit as files write it -> its value in µV (every voltage is read as µV)
TO_MICROVOLT = {name: factor for names, factor in (
    (("v", "volt", "volts"), 1e6), (("mv", "millivolt", "millivolts"), 1e3),
    (("uv", "µv", "μv", "microvolt", "microvolts"), 1.0), (("nv", "nanovolt", "nanovolts"), 1e-3)) for name in names}
VOLTAGE_UNITS = set(TO_MICROVOLT)


def microvolt_factor(unit) -> float | None:
    """How many µV one `unit` is (None: not a voltage)."""
    return TO_MICROVOLT.get(str(unit or "").strip().lower())


def not_microvolt(x, channels=None) -> list:
    """Channel ids (of `channels`, default all) whose values are not in µV."""
    return [c for c in (x.channels if channels is None else channels) if x.unit_of(c) != MICROVOLT]


def power_unit(unit: str) -> str:
    """The unit of a power spectral density of values in `unit` ("µV" -> "µV²/Hz")."""
    return f"{unit}²/Hz" if unit else "1/Hz"


def electrode_summary(electrodes: dict) -> str:
    """ "32 channels: positions (probe), impedance, location" — what the electrodes dict holds."""
    keys = {k for e in electrodes.values() for k in e}
    frames = sorted({e.get("frame") for e in electrodes.values() if e.get("frame")})
    what = []
    if {"x", "y"} & keys:
        what.append("positions" + (f" ({', '.join(frames)})" if frames else ""))
    what += [k for k in ("impedance", "location", "group", "type", "unit") if k in keys]
    return f"{len(electrodes)} channels: {', '.join(what) or 'no details'}"


@dataclass
class ChannelData(DataObject):
    fs: float = 1.0
    channels: list = field(default_factory=list)       # channel ids (usually ints)
    channel_names: list = field(default_factory=list)  # optional human names
    header: dict = field(default_factory=dict)         # recorder/reader header
    source: dict = field(default_factory=dict)         # {"format", "path", "name"}
    history: list = field(default_factory=list)        # processing steps applied
    # artifact annotations (see nims/framework/datatype/annotations.py) — travel with the data, never cut it
    bad_intervals: list = field(default_factory=list)  # [[t_start, t_end], ...] absolute seconds
    bad_channels: list = field(default_factory=list)   # channel ids excluded from analysis
    electrodes: dict = field(default_factory=dict)     # per channel id (text): electrode facts from the file
    recording: dict = field(default_factory=dict)      # start, subject, filters, device, session (module docstring)
    unit: str = MICROVOLT                              # the values' unit (module docstring)
    channel_units: dict = field(default_factory=dict)  # channel id (text) -> unit, where it is not `unit`

    @property
    def n_channels(self) -> int:
        return len(self.channels)

    def unit_of(self, channel_id) -> str:
        """The unit of one channel's values."""
        return self.channel_units.get(str(channel_id), self.unit)

    def units(self) -> list[str]:
        """The unit of every channel, in row order."""
        return [self.unit_of(c) for c in self.channels]

    def power_units(self, per_hz: bool = True) -> dict:
        """unit / channel_units of this data's power: "µV" -> "µV²/Hz" (a density) or "µV²" (per_hz=False)."""
        f = power_unit if per_hz else (lambda u: f"{u}²")
        return dict(unit=f(self.unit), channel_units={k: f(v) for k, v in self.channel_units.items()})

    def common_unit(self) -> str:
        """The unit every channel is in ("" when they are in several): what a window labels its axis with."""
        units = set(self.units())
        return next(iter(units)) if len(units) == 1 else ("" if units else self.unit)

    def mixed_units(self) -> bool:
        """Channels in more than one unit."""
        return len(set(self.units())) > 1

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
                    header=self.header, source=self.source, history=list(self.history),
                    bad_intervals=[list(iv) for iv in self.bad_intervals], bad_channels=list(self.bad_channels),
                    electrodes=dict(self.electrodes), recording=dict(self.recording), unit=self.unit,
                    channel_units=dict(self.channel_units))

    def electrode(self, channel_id) -> dict:
        """What the file says about this channel's electrode ({} when nothing)."""
        return self.electrodes.get(str(channel_id), {})

    def renumber_electrodes(self, old_to_new) -> dict:
        """The electrodes dict for channels given new ids: old_to_new is {old id: new id} or [(old id, new id)]
        (a channel copied twice gets both new ids); channels not in it are dropped."""
        pairs = old_to_new.items() if isinstance(old_to_new, dict) else old_to_new
        return {str(new): dict(self.electrodes[str(old)]) for old, new in pairs if str(old) in self.electrodes}

    def renumber_units(self, old_to_new) -> dict:
        """channel_units for channels given new ids (as renumber_electrodes)."""
        pairs = old_to_new.items() if isinstance(old_to_new, dict) else old_to_new
        return {str(new): self.channel_units[str(old)] for old, new in pairs if str(old) in self.channel_units}

    def annotation_summary(self) -> dict:
        """Brief artifact info for block faces (empty when there are no annotations)."""
        out = {}
        if self.bad_intervals:
            total = sum(b - a for a, b in self.bad_intervals)
            out["artifacts"] = f"{len(self.bad_intervals)} intervals ({total:.2f} s)"
        if self.bad_channels:
            out["bad ch"] = ", ".join(map(str, self.bad_channels))
        return out

    def _common_meta(self) -> dict:
        out = dict(fs=self.fs, channels=list(self.channels), channel_names=list(self.channel_names),
                   header=self.header, source=self.source, history=self.history,
                   bad_intervals=self.bad_intervals, bad_channels=self.bad_channels)
        if self.electrodes:
            out["electrodes"] = self.electrodes
        if self.recording:
            out["recording"] = self.recording
        if self.unit != MICROVOLT:
            out["unit"] = self.unit
        if self.channel_units:
            out["channel_units"] = dict(self.channel_units)
        return out

    def _common_details(self) -> dict:
        d = {"name": self.source.get("name", "-"), "path": self.source.get("path", "-"), **self.summary(),
             "channel ids": list(self.channels), "unit": self.unit}
        if self.channel_units:
            d["channel units"] = dict(self.channel_units)
        if self.channel_names:
            d["channel names"] = list(self.channel_names)
        if self.recording:
            d["recording"] = dict(self.recording)
        if self.electrodes:
            d["electrodes"] = electrode_summary(self.electrodes)
            d["electrode per channel"] = {k: v for k, v in self.electrodes.items()}
        return d

    def _tail_details(self, d: dict) -> dict:
        if self.bad_intervals:
            d["bad intervals (s)"] = [list(iv) for iv in self.bad_intervals]
        if self.bad_channels:
            d["bad channels"] = list(self.bad_channels)
        if self.history:
            d["history"] = self.history
        if self.header:
            d["header"] = to_jsonable(self.header)
        return d
