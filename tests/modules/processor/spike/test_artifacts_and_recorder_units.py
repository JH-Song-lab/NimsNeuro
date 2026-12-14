"""Spike blocks with artifact marks and with units sorted in the recorder (bug sweep, area 2): recorder units start
at the recording, Curation / Firing Rate / Burst detection count the clean time and spikes only, PSTH windows that
are not whole bins, zero-lag pairs in an autocorrelogram, aligned peaks in bad intervals, bad channels."""
import os

import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS, READERS
from nims.framework.core.warnings import collect
from nims.framework.datatype import ClusterData, EventData, SignalData, SpikeData
from nims.framework.datatype.lazy import close_files

load_plugins()
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
FS = 1000.0


def run(name, inputs, **kw):
    spec = PROCESSORS[name]
    with collect():
        return spec.run(spec.params_cls(**kw), inputs)


def clusters(peaks, t0=0.0, dur=10.0, bad=(), channels=None):
    peaks = np.asarray(peaks, np.int64)
    ch = np.ones(len(peaks), np.int64) if channels is None else np.asarray(channels, np.int64)
    return ClusterData(fs=FS, t0=t0, channels=sorted(set(ch.tolist())), waveforms=np.zeros((len(peaks), 0), np.float32),
                       spike_channel=ch, peak_index=peaks, labels=np.zeros(len(peaks), np.int64),
                       features=np.zeros((len(peaks), 0)),
                       metrics=[{"channel": c, "label": 0, "n": int((ch == c).sum())} for c in sorted(set(ch.tolist()))],
                       detection={"duration_s": dur}, bad_intervals=[list(b) for b in bad])


def test_recorder_units_start_at_the_recording():
    """Blackrock .nev units: spike positions count from the recording's first sample and rates use its length."""
    path = os.path.join(ROOT, "testdata", "blackrock", "version_2_2", "events", "digital_input_trellis",
                        "digital_input_trellis.ns5")
    out = READERS["Blackrock NSx"].func(path)
    if not isinstance(out, dict) or "units" not in out:
        close_files()
        return
    x, u = out["out"], out["units"]
    assert abs(u.t0 - x.t0) < 1e-9 and abs(u.detection["duration_s"] - x.duration) < 1e-6
    assert u.peak_times.min() >= x.t0 and u.peak_times.max() <= x.t0 + x.duration + 1e-6
    close_files()


def test_curation_counts_the_clean_time_of_clusters_with_their_own_marks():
    c = clusters(np.arange(0, 5000, 500), t0=10.0, dur=10.0, bad=[(15.0, 20.0)])   # 10 spikes in 5 s clean
    m = run("Spike Curation", {"clusters": c})["clusters"].metrics[0]
    assert m["rate_hz"] == 2.0 and m["presence"] == 1.0
    art = clusters(np.arange(0, 10000, 500), t0=10.0, dur=10.0, bad=[(15.0, 20.0)])  # + 10 spikes inside the mark
    assert run("Spike Curation", {"clusters": art})["clusters"].metrics[0]["rate_hz"] == 2.0


def test_firing_rate_takes_overlapping_marks_off_once():
    c = clusters([500, 4200, 4500, 4700], dur=5.0, bad=[(1.0, 3.0), (2.0, 4.0), (2.0, 4.0)])   # 4 clean in 2 s
    row = run("Firing Rate", {"spikes": c}, reject_bad=True)["table"].df.iloc[0]
    assert row["duration_s"] == 2.0 and row["mean_rate_hz"] == 2.0


def test_burst_detection_leaves_artifact_spikes_out_before_looking_for_bursts():
    clean = [1000, 1005, 1010, 1100, 1105, 1110]                 # two bursts of 3 (5 ms apart, 90 ms between)
    art = [1150, 1152, 1154]                                      # artifact spikes inside the mark, 40 ms after
    c = clusters(clean + art, dur=10.0, bad=[(1.14, 1.16)])
    row = run("Burst detection", {"spikes": c}, reject_bad=True)["table"].df.iloc[0]
    assert row["bursts"] == 2 and row["spikes"] == 6 and row["pct_spikes_in_bursts"] == 100.0
    assert abs(row["bursts_per_min"] - 2 / ((10.0 - 0.02) / 60)) < 1e-9
    # Poisson surprise: 100 artifact spikes in a short mark do not raise the unit's rate
    rng = np.random.default_rng(0)
    base = np.sort(rng.choice(np.arange(0, 10000), 15, replace=False))
    burst = np.arange(2000, 2030, 3)
    noise = np.arange(5000, 5100)
    plain = clusters(np.sort(np.r_[base, burst]), dur=10.0, bad=[(5.0, 5.2)])
    loud = clusters(np.sort(np.r_[base, burst, noise]), dur=10.0, bad=[(5.0, 5.2)])
    a = run("Burst detection", {"spikes": plain}, method="Poisson surprise", reject_bad=True)["table"].df.iloc[0]
    b = run("Burst detection", {"spikes": loud}, method="Poisson surprise", reject_bad=True)["table"].df.iloc[0]
    assert a["bursts"] >= 1 and b["bursts"] == a["bursts"] and b["spikes"] == a["spikes"]


def test_psth_windows_that_are_not_whole_bins():
    ev = EventData(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), labels=["s"] * 5)
    t = np.arange(0.05, 10.0, 0.1)                                # 0.05, 0.15, 0.25 … after each event
    sp = SpikeData(fs=10000.0, channels=[0], peak_index=np.round(t * 10000).astype(np.int64),
                   spike_channel=np.zeros(len(t), np.int64), waveforms=np.zeros((len(t), 4), np.float32))
    row = run("PSTH", {"spikes": sp, "events": ev}, before=0.0, after=0.25, bin_ms=100.0, rows="per unit")["table"].df.iloc[0]
    assert row["response_hz"] == 8.0                              # 2 spikes in [0, 0.25) per trial
    mix = np.sort(np.array([0.98, 1.98, 2.98, 3.98, 4.98, 1.08]))  # baseline at -20 ms, one spike at +80 ms
    sp = SpikeData(fs=10000.0, channels=[0], peak_index=np.round(mix * 10000).astype(np.int64),
                   spike_channel=np.zeros(len(mix), np.int64), waveforms=np.zeros((len(mix), 4), np.float32))
    row = run("PSTH", {"spikes": sp, "events": ev}, before=0.05, after=0.15, bin_ms=100.0, rows="per unit")["table"].df.iloc[0]
    assert row["peak_hz"] == 2.0 and row["peak_latency_ms"] == 100.0   # the bin across 0 is not "after"


def test_an_autocorrelogram_counts_two_spikes_at_the_same_time():
    from nims.modlib.internal.spike.correlogram import correlogram
    centers, counts = correlogram(np.array([1.0, 1.0, 2.0]), None, bin_ms=1.0, window_ms=5.0)
    assert counts.sum() == 2                                      # the pair, both ways; never a spike with itself


def test_an_aligned_peak_moved_into_a_bad_interval_is_left_out():
    d = np.zeros((1, 2000), np.float32)
    d[0, 999] = 120.0                                             # detected (positive) just before the mark …
    d[0, 1000] = -80.0                                            # … its negative peak is inside it
    x = SignalData(data=d, fs=2000.0, channels=[1])
    x.bad_intervals = [[0.5, 0.6]]
    s = run("Spike Detection", {"in": x}, method="µV", mode="High", high=50.0, align="Negative peak")["spikes"]
    assert not len(s.peak_times) or not np.any((s.peak_times >= 0.5) & (s.peak_times < 0.6))


def test_units_of_bad_channels_are_left_out_with_leave_out_artifacts():
    c = clusters([100, 900, 1900, 2900, 150, 950, 1950, 2950], channels=[1, 1, 1, 1, 2, 2, 2, 2], dur=4.0)
    c.bad_channels = [2]
    ev = EventData(np.array([1.0, 2.0]), labels=["s", "s"])
    for name, inputs in (("Firing Rate", {"spikes": c}), ("ISI Histogram", {"spikes": c}),
                         ("Correlogram", {"spikes": c}), ("Burst detection", {"spikes": c}),
                         ("PSTH", {"spikes": c, "events": ev})):
        df = run(name, inputs, reject_bad=True)["table"].df
        assert set(df["channel"]) == {1}, name
        df = run(name, inputs, reject_bad=False)["table"].df
        assert set(df["channel"]) == {1, 2}, name


def test_psth_peak_is_never_from_spikes_past_the_window():
    ev = EventData(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), labels=["s"] * 5)
    late = np.array([1.12, 2.12, 3.12, 4.12, 5.12])               # 120 ms after: past after = 100 ms
    sp = SpikeData(fs=10000.0, channels=[0], peak_index=np.round(late * 10000).astype(np.int64),
                   spike_channel=np.zeros(5, np.int64), waveforms=np.zeros((5, 4), np.float32))
    row = run("PSTH", {"spikes": sp, "events": ev}, before=0.05, after=0.10, bin_ms=100.0, rows="per unit")["table"].df.iloc[0]
    assert row["peak_hz"] == 0.0 and np.isnan(row["peak_latency_ms"]) and row["response_hz"] == 0.0


def test_curation_and_bursts_give_the_same_answer_whatever_the_start_time():
    """Spikes on the edges of a bad interval count the same at t0 = 0 and at t0 = 100 s."""
    for t0 in (0.0, 100.0):
        c = clusters([1200, 2200], t0=t0, dur=4.0, bad=[(t0 + 1.2, t0 + 2.2)])   # one in (on its start), one out
        assert run("Spike Curation", {"clusters": c})["clusters"].metrics[0]["rate_hz"] == 0.333, t0   # 1 in 3 s
    for t0, bad in ((0.0, [(1.1, 2.1)]), (100.1, [(101.2, 102.2)])):   # the mark at 1.1–2.1 s from the start
        peaks = [100, 105, 110, 1150, 1160, 2100, 2105, 2110]           # two clean bursts (one on the mark's end)
        c = clusters(peaks, t0=t0, dur=4.0, bad=bad)                    # and two spikes inside it
        row = run("Burst detection", {"spikes": c}, reject_bad=True)["table"].df.iloc[0]
        assert row["bursts"] == 2, t0
