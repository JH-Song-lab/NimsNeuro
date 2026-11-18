"""Writer: MNE-Python FIF (.fif), float32 in volts. Needs mne.

Keeps: channel names (made unique), t0 (first_samp), bad channels (info["bads"]), bad intervals
(BAD_artifact annotations), recording events (SignalData.event_times / event_labels) as ordinary
annotations (description = label, duration 0, onset on the raw clock, so MNE / MNE-BIDS / EEGLAB see
them, e.g. with mne.events_from_annotations). Channel ids, history, header and the exact events ride
along as JSON in info["description"] and are restored by the MNE reader. Channel type is "eeg" by
default (option ch_type, e.g. "seeg", "ecog", "misc"). The data is copied to float64 once while writing.

Events as MNE sees them: onsets are float32 (FIF format; ~0.5 µs at 10 s, ~0.25 ms after 1 h), labels
that are not Latin-1 are written as "&#NNNN;" escapes by MNE, labels starting with "BAD" are saved as
"event BAD…" (MNE would treat them as bad segments), and events outside the recording are dropped by
MNE. The NIMS reader restores the exact float64 times and labels (and the events outside the recording)
from the JSON as long as the annotations still match it (if they were edited in MNE, the annotations win).
"""
from __future__ import annotations

import numpy as np

from nims.framework.core.warnings import warn
from nims.framework.datatype import SignalData

from nims.framework.io.writer_registry import writer
from nims.modlib.internal.io.writer_meta import meta_json, not_bad, recording_events, unique_names, warn_renamed

DESCRIPTION_PREFIX = "NIMS:"
MAX_META_EVENTS = 200_000  # exact copy of the events in the JSON (more: annotations only)


@writer("MNE FIF", extension="fif", data_types=(SignalData,), description="MNE-Python FIF (.fif)",
        options={"ch_type": "eeg"})
def write_fif(obj: SignalData, path: str, ch_type: str = "eeg"):
    import mne
    names = unique_names(obj)
    info = mne.create_info(names, float(obj.fs), ch_types=ch_type, verbose="error")
    info["bads"] = [names[obj.row_of(c)] for c in obj.bad_channels if c in obj.channels]
    first = int(round(obj.t0 * obj.fs))
    t_first = first / float(obj.fs)  # raw.first_time: annotation onsets are relative to it
    times, labels = recording_events(obj, "MNE FIF")
    extra = {}
    if 0 < len(times) <= MAX_META_EVENTS:
        extra["events"] = [[float(t), s] for t, s in zip(times, labels)]
    # meta without the (possibly large) header and the events (exact copy above) so the description stays small
    info["description"] = DESCRIPTION_PREFIX + meta_json(obj.derive(obj.data[:, :0], header={}),
                                                         drop=("event_labels",), **extra)
    raw = mne.io.RawArray(np.asarray(obj.data, np.float64) * 1e-6, info, first_samp=first, verbose="error")
    on = [a - t_first for a, _ in obj.bad_intervals]
    dur = [b - a for a, b in obj.bad_intervals]
    desc = ["BAD_artifact"] * len(on)
    if len(times):
        rel = times - t_first
        inside = (rel >= 0) & (rel <= obj.n_samples / float(obj.fs))  # what MNE keeps (set_annotations)
        if not inside.all():
            kept = " (NIMS restores them from its metadata)" if extra else ""
            warn(f"MNE FIF: {int((~inside).sum())} event(s) outside the recording are not stored as annotations"
                 f"{kept}.")
        renamed = []
        on += list(rel[inside])
        dur += [0.0] * int(inside.sum())
        desc += [not_bad(s, "MNE FIF", renamed) for s, k in zip(labels, inside) if k]
        warn_renamed(renamed, "MNE FIF")
    if on:
        raw.set_annotations(mne.Annotations(on, dur, desc), emit_warning=False)
    raw.save(path, fmt="single", overwrite=True, verbose="error")
