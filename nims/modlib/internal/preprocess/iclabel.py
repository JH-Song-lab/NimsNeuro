"""ICLabel: estimate what each ICA component is (brain, muscle, eye, heart, line noise, channel noise,
other), used by the ICA blocks (FastICA artifact removal, Extended Infomax ICA; private module: not a block).

ICLabel (Pion-Tonachini et al. 2019, EEGLAB) is a network trained on scalp EEG. It looks at three
features of each component: its scalp map (32x32 image interpolated from the electrode positions),
its power spectrum (1-100 Hz) and its autocorrelation. The features and the network come from the
optional packages mne-icalabel + onnxruntime (pip install -e ".[iclabel]"; PyTorch works too).

Electrode positions come from the channel names in the standard 10-05 system (Fp1, Cz, O2, ...), so
every channel used by the ICA needs such a name. ICLabel was trained on EEG referenced to the common
average and filtered 1-100 Hz; other data still gets labels, but they are less reliable.

Scaling follows EEGLAB's defaults (what ICLabel was trained on): component activations in RMS µV and
scalp maps with RMS 1.

mne-icalabel's feature functions are private API (tested with mne-icalabel 0.10).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

CLASSES = ["Brain", "Muscle", "Eye", "Heart", "Line noise", "Channel noise", "Other"]
ARTIFACT_CLASSES = ["Muscle", "Eye", "Heart", "Line noise", "Channel noise"]
MONTAGES = ("colin27_1005", "standard_1005")  # MNE >= 1.13 name first ("standard_1005" goes in 1.14)
INSTALL = "pip install mne mne-icalabel onnxruntime"


def _import():
    try:
        import mne  # noqa: F401
        from mne_icalabel.iclabel.features import _eeg_autocorr, _eeg_autocorr_welch, _eeg_rpsd, _eeg_topoplot
        from mne_icalabel.iclabel.network import run_iclabel
    except ImportError as e:
        raise ValueError(f"ICLabel needs the packages mne and mne-icalabel, and PyTorch or onnxruntime "
                         f"({INSTALL}; missing: {e.name or e}).") from None
    return _eeg_topoplot, _eeg_rpsd, _eeg_autocorr_welch, _eeg_autocorr, run_iclabel


def _montage_name() -> str:
    import mne
    builtin = set(mne.channels.get_builtin_montages())
    return next((m for m in MONTAGES if m in builtin), MONTAGES[-1])


def electrode_names(x, rows) -> list[str]:
    """10-05 names of the channels `rows` (name, else id). Raises ValueError listing the ones not found."""
    _import()
    import mne
    montage = mne.channels.make_standard_montage(_montage_name())
    known = {n.lower(): n for n in montage.ch_names}
    names, missing = [], []
    for r in rows:
        for cand in (x.channel_names[r] if r < len(x.channel_names) else "", x.channels[r]):
            hit = known.get(str(cand).strip().lower())
            if hit:
                names.append(hit)
                break
        else:
            missing.append(x.channel_label(r))
    if missing:
        shown = ", ".join(missing[:8]) + (" ..." if len(missing) > 8 else "")
        raise ValueError("ICLabel needs scalp EEG channels named in the 10-20 system (Fp1, Cz, O2, ...) "
                         f"to place them on the head. No position for: {shown}. Rename them in the "
                         "Channel editor, or mark non-EEG channels bad so the ICA leaves them out.")
    if len(set(names)) != len(names):
        raise ValueError("ICLabel: two channels have the same electrode name.")
    return names


def classify(x, rows, A: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Probabilities (n_components, 7) in the order of CLASSES.

    x: the ICA input; rows: the channels the ICA used; A: mixing matrix (channels x components, µV);
    S: component time courses (components x samples, unit variance)."""
    topoplot, rpsd, autocorr_welch, autocorr, run_iclabel = _import()
    import mne
    names = electrode_names(x, rows)
    k = A.shape[1]
    rms = np.sqrt(np.mean(A ** 2, axis=0))
    rms[rms == 0] = 1.0
    icawinv = A / rms                                  # scalp maps with RMS 1
    icaact = np.asarray(S, np.float64) * rms[:, None]  # activations in RMS µV

    with mne.utils.use_log_level("error"):
        head = mne.io.RawArray(np.zeros((len(names), 1)), mne.create_info(names, x.fs, "eeg"))
        head.set_montage(_montage_name(), match_case=False)
        comps = mne.io.RawArray(icaact, mne.create_info([f"IC{j + 1}" for j in range(k)], x.fs, "misc"))
    ica = SimpleNamespace(n_components_=k)
    topo = topoplot(head, icawinv, names)
    psd = rpsd(comps, ica, icaact)
    ac = (autocorr_welch if icaact.shape[1] > 5 * x.fs else autocorr)(comps, ica, icaact)
    probs = run_iclabel(topo * 0.99, psd * 0.99, ac * 0.99, backend=None)
    return np.asarray(probs, np.float64)
