"""Reader: CED Spike2 (.smr). Needs neo; the samples stay in the file and are read in parts when used.

The probe parses the file header and block index only (neo parse_header), not the samples.

Spike2 channels can have different sampling rates (e.g. EMG at 5 kHz, others at 1 kHz). Channels are grouped by
rate: a file with one rate gives one signal (the data block's port "out"); a file with several gives one signal
per rate, and the data block shows one output per rate ("5000 Hz", "1000 Hz"), each a normal signal (to put them
together: Resample, then Stitch (channels)). Channel numbers stay the ones of the file (1, 2, … in file order),
so they never repeat between outputs. Within a rate, channels that are shorter or start later than the others
are cut to the time they all cover (a warning says so).

Sorted units: WaveMark channels give a second output "units" (Clusters: one unit per WaveMark code on its channel,
with the stored waveforms; nims/modlib/internal/io/sorted_units.py).

Events: every event / marker channel (Keyboard, TextMark, DigMark, Marker, event channels) gives the recording's
events: kind = the channel's name, label = the marker's text or code (a key press as its character), the
channel's name for plain events. Every output gets the same events.
"""
import numpy as np

from nims.api import FileArray, SignalData, open_file, reader, warn
from nims.modlib.internal.io.neo_io import UNIT_TO_UV, neo_event_count, neo_events
from nims.modlib.internal.io.recording_info import from_neo, share_recording
from nims.modlib.internal.io.sorted_units import neo_unit_count, neo_units, probe_with_units, with_units
from nims.modlib.internal.io.reader_common import electrodes_from, source_info
from nims.modlib.internal.io.reader_probe import signal_probe



def _open(path: str):
    from neo.rawio import Spike2RawIO
    r = Spike2RawIO(filename=path, try_signal_grouping=False)
    r.parse_header()
    return r


def port_name(fs: float) -> str:
    return f"{fs:g} Hz"


def rate_groups(r) -> list[tuple[float, list[int]]]:
    """[(sampling rate, channel indices)] in the order the rates first appear (one stream per channel)."""
    groups: dict[float, list[int]] = {}
    for c in range(len(r.header["signal_channels"])):
        groups.setdefault(round(float(r.get_signal_sampling_rate(stream_index=c)), 6), []).append(c)
    return list(groups.items())


def _span(r, chans: list[int], fs: float) -> tuple[float, list[int], list[int]]:
    """(common start time, first sample of each channel, common number of samples) of channels sharing `fs`."""
    starts = [float(r.get_signal_t_start(0, 0, stream_index=c)) for c in chans]
    sizes = [int(r.get_signal_size(0, 0, stream_index=c)) for c in chans]
    t0 = max(starts)
    skip = [int(round((t0 - s) * fs)) for s in starts]
    n = max(0, min(size - k for size, k in zip(sizes, skip)))
    return t0, skip, n


def probe_smr(path: str) -> dict:
    r = _open(path)
    sig = r.header["signal_channels"]
    header = {"channel_names": [str(s["name"]) for s in sig], "units": sorted({str(s["units"]) for s in sig})}
    groups = rate_groups(r)
    if len(groups) <= 1:
        fs, chans = groups[0] if groups else (None, [])
        n = _span(r, chans, fs)[2] if chans else 0
        n_ev = neo_event_count(r)
        return probe_with_units(signal_probe("smr", len(sig), n, fs, header, **({"events": n_ev} if n_ev else {})),
                                neo_unit_count(r))
    outputs = {}
    for fs, chans in groups:
        outputs[port_name(fs)] = {"kind": "signal", "channels": len(chans),
                                  "samples": _span(r, chans, fs)[2]}
    summary = {"format": "smr", "channels": len(sig),
               "outputs": " · ".join(f"{p}: {o['channels']} ch" for p, o in outputs.items())}
    n_ev = neo_event_count(r)
    if n_ev:
        summary["events"] = n_ev
    return probe_with_units({"kind": "signal", "summary": summary,
                             "header": dict(header, rates_hz=[fs for fs, _ in groups]), "outputs": outputs},
                            neo_unit_count(r))


def smr_read_part(path: str, rows, start: int, stop: int, chans: list, skip: list, gains: list,
                  offsets: list | None = None) -> np.ndarray:
    """Samples start..stop (of the common span) of one rate group, (rows, samples) float32 (FileArray's reader).
    Each channel is its own neo stream, `skip` samples later in its own stream than the span's start."""
    r = open_file(path, _open)
    rows = range(len(chans)) if rows is None else [int(i) for i in np.atleast_1d(rows)]
    out = np.empty((len(rows), stop - start), np.float32)
    for i, row in enumerate(rows):
        k = skip[row]
        out[i] = r.get_analogsignal_chunk(0, 0, k + start, k + stop, stream_index=chans[row]).ravel() * gains[row]
        if offsets and offsets[row]:
            out[i] += np.float32(offsets[row])
    return out


def _to_uv(ch) -> float:
    """µV per unit of one channel (1 for channels that are not voltages)."""
    return UNIT_TO_UV.get(str(ch["units"]).strip().lower(), 1.0)


def _offset(ch) -> float:
    """The channel's offset in its own unit (value = raw × gain + offset; 0 when the header has none)."""
    return float(ch["offset"]) if "offset" in (ch.dtype.names or ()) else 0.0


def _signal(r, path: str, fs: float, chans: list[int], events) -> SignalData:
    """The channels sharing `fs`, their samples left in the file (read in parts when used; the reader registry
    reads them at once when they fit in memory)."""
    sig = r.header["signal_channels"]
    t0, skip, n = _span(r, chans, fs)
    sizes = [int(r.get_signal_size(0, 0, stream_index=c)) for c in chans]
    if len(set(sizes)) > 1 or any(skip):
        warn(f"Spike2: the {port_name(fs)} channels do not cover the same time; they are cut to the "
             f"{n / fs:.3f} s they all have")
    data = FileArray(path, smr_read_part, shape=(len(chans), n),
                     args={"chans": list(chans), "skip": list(skip),
                           "gains": [float(sig[c]["gain"]) * _to_uv(sig[c]) for c in chans],
                           "offsets": [_offset(sig[c]) * _to_uv(sig[c]) for c in chans]})   # µV, like every reader
    ids = [c + 1 for c in chans]
    return SignalData(
        data=data, fs=fs, t0=t0, channels=ids,
        electrodes=electrodes_from(ids, unit=["uV" if str(sig[c]["units"]).strip().lower() in UNIT_TO_UV
                                              else str(sig[c]["units"]) for c in chans]),
        channel_names=[str(sig[c]["name"]) for c in chans],
        header={"signal_channels": [dict(zip(sig.dtype.names, map(str, sig[c]))) for c in chans]},
        source=source_info(path, "smr"), events=events, recording=from_neo(r),
    )


@reader("Spike2 SMR", extensions=["smr"], description="CED Spike2 (.smr)", probe=probe_smr)
def read_smr(path: str):
    """One SignalData, or {"<rate> Hz": SignalData} when the channels have different sampling rates."""
    r = _open(path)
    groups = rate_groups(r)
    if not groups:
        raise ValueError("This Spike2 file has no waveform channels.")
    events = neo_events(r)
    if len(groups) == 1:
        value = _signal(r, path, *groups[0], events)
    else:
        value = {port_name(fs): _signal(r, path, fs, chans, events) for fs, chans in groups}
    first = value if not isinstance(value, dict) else next(iter(value.values()))
    units = neo_units(r, "Spike2 WaveMark", groups[0][0], source=source_info(path, "smr"), t0=first.t0,
                      duration_s=first.duration)
    return share_recording(with_units(value, units))
