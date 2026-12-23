"""Signal generator, realistic recording: neurons around the probe are found with their ground truth, and
the preset works end to end."""
import numpy as np
from scipy import signal

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.modules.processor.custom import signal_generator as G
from nims.modlib.internal.synth import geometry, neurons

load_plugins()
SPEC = PROCESSORS[G.BLOCK_NAME]


def S(kind, channels=None, on=True, **settings):
    return kind, channels, on, settings


def signals(*specs) -> list:
    out = []
    for kind, channels, on, settings in specs:
        s = G.new_signal(kind, out, **settings)
        s.channels, s.on = channels, on
        out.append(s)
    return out


def params(*specs, **rec) -> G.SignalGeneratorParams:
    rec = {"fs": 1000.0, "duration": 2.0, **rec}
    return G.SignalGeneratorParams(**rec, signals=G.format_signals(signals(*specs)))


def gen(*specs, **rec):
    return SPEC.run(params(*specs, **rec), {})["out"]


QUIET = dict(distant=0, fluctuation_pct=0.0, burst_pct=0.0, jitter_pct=0.0)    # one plain neuron at a time


def test_neurons_footprint_detection_and_ground_truth():
    rec = dict(n_channels=16, fs=30000.0, duration=10.0, probe=geometry.LINEAR, pitch_um=50.0)
    one = S(G.NEURONS, neurons=1, max_dist_um=10.0, amplitude_uv=500.0, rate_hz=8.0, **QUIET)
    x = gen(one, **rec)
    truth = x.header["generated"]["neurons"]
    assert len(truth) == 1 and truth[0]["spikes"] == x.header["generated"]["neuron spikes"] > 20
    best = truth[0]["best_channel"]
    ptp = np.ptp(x.data, axis=1)
    assert int(np.argmax(ptp)) + 1 == best and ptp.max() > 100                 # biggest on its own channel …
    far = [c for c in range(1, 17) if abs(c - best) >= 3]
    assert ptp[np.array(far) - 1].max() < ptp.max() / 4                        # … small three channels away
    noisy = gen(one, S(G.NOISE, rms_uv=5.0), **rec).data[best - 1]
    below = noisy < -5 * 5.0
    crossings = np.flatnonzero(below[1:] & ~below[:-1])
    found = 1 + np.sum(np.diff(crossings) > 30) if len(crossings) else 0     # 1 ms dead time
    assert 0.95 * truth[0]["spikes"] <= found <= 1.02 * truth[0]["spikes"], (found, truth)
    # each neuron has its own random numbers: adding neurons leaves the first ones as they were
    more = gen(S(G.NEURONS, neurons=4, max_dist_um=10.0, amplitude_uv=500.0, rate_hz=8.0, **QUIET), **rec)
    assert more.header["generated"]["neurons"][0] == truth[0]
    assert np.array_equal(gen(one, **rec).data, x.data)                      # same seed, same recording
    # distant neurons: a low background hash on every channel, no big spikes (the near one stays as it was)
    hash_ = gen(S(G.NEURONS, neurons=1, max_dist_um=10.0, amplitude_uv=500.0, rate_hz=8.0,
                  **dict(QUIET, distant=300)), **rec).data - x.data
    assert np.all((hash_.std(axis=1) > 0.5) & (hash_.std(axis=1) < 20)) and np.abs(hash_).max() < ptp.max() / 2


def test_realistic_recording_end_to_end():
    rec, sigs = G.preset_signals(G.PRESETS[0])
    assert [s.kind for s in sigs] == [G.ELECTRODES, G.NOISE, G.LFP_BG, G.NEURONS, G.BODY, G.AMPLIFIER]
    assert rec == dict(n_channels=32, fs=30000.0, probe=geometry.LINEAR, pitch_um=50.0) and len({s.id for s in sigs}) == 6
    p = G.SignalGeneratorParams(duration=5.0, signals=G.format_signals(sigs), **rec)
    x = SPEC.run(p, {})["out"]
    gen_info = x.header["generated"]
    assert not np.isnan(x.data).any() and gen_info["neuron spikes"] > 100 and len(gen_info["neurons"]) == 48
    hp = signal.sosfiltfilt(signal.butter(3, [300, 6000], "band", fs=30000.0, output="sos"), x.data, axis=1)
    assert np.all((hp.std(axis=1) > 4) & (hp.std(axis=1) < 40))
    band = PROCESSORS["Frequency filter"]                                    # 300–6000 Hz, as before sorting
    filtered = band.run(band.params_cls(), {"in": x})["out"]
    spec = PROCESSORS["Spike Detection"]
    found = spec.run(spec.params_cls(), {"in": filtered})["spikes"].n_spikes
    assert 100 < found < 3 * gen_info["neuron spikes"], (found, gen_info["neuron spikes"])
    assert [d[0] for d in SPEC.describe(p)] == ["Electrodes", "Noise", "LFP background", "Neurons", "Body artifacts",
                                                "Amplifier / ADC"]
    for name in G.PRESETS[1:]:                                               # every preset makes a recording
        rec, sigs = G.preset_signals(name)
        y = SPEC.run(G.SignalGeneratorParams(duration=3.0, signals=G.format_signals(sigs), **rec), {})["out"]
        assert y.n_channels == rec["n_channels"] and not np.isnan(y.data).any() and np.abs(y.data).max() > 20
