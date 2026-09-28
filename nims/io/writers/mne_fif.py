"""Writer: MNE-Python FIF (.fif), float32 in volts. Needs mne.

Keeps: channel names (made unique), t0 (first_samp), bad channels (info["bads"]), bad intervals
(BAD_artifact annotations). Channel ids, history and header ride along as JSON in
info["description"] and are restored by the MNE reader. Channel type is "eeg" by default
(option ch_type, e.g. "seeg", "ecog", "misc"). The data is copied to float64 once while writing.
"""
from __future__ import annotations

import numpy as np

from nims.data import SignalData

from . import writer
from ._meta import meta_json, unique_names

DESCRIPTION_PREFIX = "NIMS:"


@writer("MNE FIF", extension="fif", data_types=(SignalData,), description="MNE-Python FIF (.fif)",
        options={"ch_type": "eeg"})
def write_fif(obj: SignalData, path: str, ch_type: str = "eeg"):
    import mne
    names = unique_names(obj)
    info = mne.create_info(names, float(obj.fs), ch_types=ch_type, verbose="error")
    info["bads"] = [names[obj.row_of(c)] for c in obj.bad_channels if c in obj.channels]
    # meta without the (possibly large) header so the description stays small
    info["description"] = DESCRIPTION_PREFIX + meta_json(obj.derive(obj.data[:, :0], header={}))
    first = int(round(obj.t0 * obj.fs))
    raw = mne.io.RawArray(np.asarray(obj.data, np.float64) * 1e-6, info, first_samp=first, verbose="error")
    if obj.bad_intervals:
        on = [a - obj.t0 for a, _ in obj.bad_intervals]
        raw.set_annotations(mne.Annotations(on, [b - a for a, b in obj.bad_intervals],
                                            ["BAD_artifact"] * len(on)))
    raw.save(path, fmt="single", overwrite=True, verbose="error")
