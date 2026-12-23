"""Test helper: call the analysis algorithms (nims/modlib/internal) the way the former PSD / Spectrogram /
Spike Detect / Spike Cluster blocks did, so the PSD / spectrogram tests stay short.
Not a test module (no test_ prefix)."""
from nims.modlib.internal.spectral.psd import compute_psd
from nims.modlib.internal.spectral.spectrogram import compute_spectrogram
from nims.modlib.internal.spike.cluster import cluster_spikes
from nims.modlib.internal.spike.detect import SpikeDetectParams, detect_spikes
from nims.modlib.internal.channels.select import select_rows

ANALYSES = ("PSD", "Spectrogram", "Spike Detect", "Spike Cluster")


def run_analysis(name, x, **params):
    if name == "PSD":
        return compute_psd(x, params.get("segment", 10.0), params.get("channels", "all"), params.get("average", False))
    if name == "Spectrogram":
        rows = select_rows(x.channels, params.get("channels", "all"))
        return compute_spectrogram(x, rows, params.get("window", 256), params.get("overlap", 50.0), {"op": "Spectrogram"})
    if name == "Spike Detect":
        return detect_spikes(x, SpikeDetectParams(**params))
    if name == "Spike Cluster":
        return cluster_spikes(x, params.get("algorithm", "KMeans"), params.get("n_clusters", 3), params.get("n_pcs", 2))
    raise KeyError(name)
