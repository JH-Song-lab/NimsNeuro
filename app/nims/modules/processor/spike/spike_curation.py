"""Viewer block: Spike Curation — spike sorting step 3, the human check after automatic sorting.

Input "clusters" (Spike Clustering, or a saved Clusters file); optional "signal" (the recording) shows each
spike in its raw trace. In the window (nims/modules/processor/spike/spike_curation_window.py) you
    label units good / MUA / noise, merge units, split a unit, give a unit another number or colour,
    select single spikes (click, drag a line across waveforms, or a box in the PCA view) and delete them
    (wrong detections) or move them to another or a new cluster,
    re-detect spikes marked at the wrong point: found again where they match a unit's shape and put in it
    (needs the signal Spike Detection got at "signal"; nims/modlib/internal/spike/realign.py),
    check units with firing rate, ISI violations, SNR, ISI histogram and auto / cross-correlograms.
Units past the limits in the block settings (ISI violations, SNR, isolation, L-ratio) are marked red; the limits
and the refractory period are the user's choice (lab criteria differ).
Every change is one entry of the edit list (nims/modlib/internal/spike/curation.py): saved with the workspace, listed
in the window, removable one by one, and recorded in the output's history.

Output: "clusters" (curated ClusterData: deleted spikes removed, metrics with group / rate / ISI / SNR).
"""
from __future__ import annotations

from dataclasses import dataclass

from nims.api import signal_bytes
from nims.api import ClusterData, SignalData, param, processor, warn
from nims.modlib.internal.spike.curation import apply_curation

BLOCK_NAME = "Spike Curation"


@dataclass
class SpikeCurationParams:
    refractory_ms: float = param(1.5, label="Refractory period (ms)", min=0.1, max=10.0, step=0.1,
                                 help="ISI violations count intervals shorter than this")
    # limits for marking units in red in the window (display only: they never change the result)
    max_isi_viol: float = param(1.0, label="Mark ISI violations above (%)", min=0.0, max=100.0, step=0.1, view=True)
    min_snr: float = param(3.0, label="Mark SNR below", min=0.0, max=100.0, step=0.5, view=True)
    min_isolation: float = param(20.0, label="Mark isolation distance below", min=0.0, max=1e4, step=1.0, view=True)
    max_lratio: float = param(0.05, label="Mark L-ratio above", min=0.0, max=10.0, step=0.01, decimals=3, view=True)
    # the curation itself, edited in the window
    edits: list = param([], label="Edits", hidden=True)
    groups: dict = param({}, label="Unit labels", hidden=True)
    based_on: dict = param({}, label="Curated inputs", hidden=True)
    # view settings (never change the result)
    channel: str = param("", label="Current channel", view=True, hidden=True)
    units: list = param([], label="Selected units", view=True, hidden=True)
    # waveform lines behind the average (nims/modlib/internal/plots/line_controls.py)
    wave_opacity: int = param(0, label="Waveform opacity", view=True, hidden=True)   # %, 0 = automatic
    wave_width: float = param(0.0, label="Waveform lines", view=True, hidden=True)   # px, 0 = automatic
    max_drawn: int = param(1200, label="Waveforms drawn", view=True, hidden=True)    # per unit
    colors: dict = param({}, label="Unit colours", view=True, hidden=True)          # {"3": "#rrggbb"}, every channel
    correlogram_ms: int = param(0, label="Correlogram window", view=True, hidden=True)   # ms, 0 = automatic


def memory(p: SpikeCurationParams, inputs) -> int:
    """Bytes needed: the units' measures (small next to the signal)."""
    return int(0.2 * signal_bytes(inputs.get("signal"))) + 4 * int(getattr(getattr(inputs.get("clusters"), "waveforms", None), "nbytes", 0))


@processor(BLOCK_NAME, inputs={"clusters": ClusterData, "signal?": SignalData}, outputs={"clusters": ClusterData},
           params=SpikeCurationParams, window=BLOCK_NAME, memory=memory)
def spike_curation(p: SpikeCurationParams, **inputs) -> dict:
    """Spike sorting step 3: label units (good / MUA / noise), merge / split units, delete or move single
    spikes, check ISI / correlograms. Every edit is listed and can be undone one by one."""
    c = inputs.get("clusters")
    if c is None:
        raise ValueError("Connect clusters (Spike Clustering) to the block.")
    return {"clusters": apply_curation(c, p.edits, p.groups, p.based_on, p.refractory_ms, warn=warn,
                                       signal=inputs.get("signal"))}
