"""Phase-amplitude coupling block: coupled vs uncoupled signals, preferred phase, surrogates, comodulogram, window."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402

from nims.modlib.internal.spectral.pac import modulation_index  # noqa: E402
from nims.framework.core import load_plugins  # noqa: E402
from nims.framework.core.params import from_dict  # noqa: E402
from nims.framework.core.registry import PROCESSORS  # noqa: E402
from nims.framework.datatype import SignalData  # noqa: E402
from nims.framework.core.block_plot import plot_of  # noqa: E402

from helpers.spike import _pump, close, main_window  # noqa: E402

load_plugins()
FS = 1000.0
NAME = "Phase-amplitude coupling"


def signals(seconds=30.0, seed=0):
    """ch1: 50 Hz bursts at the peak of a 6 Hz rhythm (coupled); ch2: a steady 50 Hz rhythm and noise (uncoupled; a
    strong slow rhythm on it would leak a little through the filter and couple for real); ch3: only the 50 Hz bursts
    of ch1 (its phase must come from ch1)."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * FS)) / FS
    # a slow rhythm whose phase drifts (a perfectly periodic one would stay coupled in the time-shifted surrogates)
    phi = 2 * np.pi * 6 * t + np.cumsum(rng.normal(0, 0.02, len(t)))
    theta = 4 * np.cos(phi)
    bursts = (1 + np.cos(phi)) * np.sin(2 * np.pi * 50 * t)
    steady = np.sin(2 * np.pi * 50 * t)
    noise = lambda: rng.normal(0, 0.5, len(t))                     # noqa: E731
    data = np.vstack([theta + bursts + noise(), steady + noise(), bursts + noise()])
    return SignalData(data=data.astype(np.float32), fs=FS, channels=[1, 2, 3])


def run(x, **params):
    spec = PROCESSORS[NAME]
    return spec.run(from_dict(spec.params_cls, {"phase_lo": 4.0, "phase_hi": 8.0, "amp_lo": 30.0, "amp_hi": 70.0,
                                                **params}), {"in": x})["table"]


def test_modulation_index():
    rng = np.random.default_rng(0)
    phase = rng.uniform(-np.pi, np.pi, 50000)
    flat, _ = modulation_index(phase, np.ones_like(phase))
    peaked, dist = modulation_index(phase, 1 + np.cos(phase))
    assert flat < 1e-6 and peaked > 0.05 and abs(dist.sum() - 1) < 1e-9


def test_coupled_channel_stands_out_with_surrogates():
    t = run(signals(), channels="1, 2", surrogates=50, seed=1)
    df = t.df
    mi1, mi2 = df["mi"]
    assert mi1 > 20 * mi2 and mi1 > 0.01
    assert abs(df["preferred_phase_rad"].iloc[0]) < 0.5                  # at the slow wave's peak
    assert df["mi_z"].iloc[0] > 5 and df["p_value"].iloc[0] < 0.05
    # the uncoupled channel: a p-value is a test (5 % of uncoupled channels fall under 0.05; checked over 24 seeds:
    # 4 %), so only its z-score is checked here, far under the coupled one
    assert df["mi_z"].iloc[1] < 3 < df["mi_z"].iloc[0] - 2
    # the phase of channel 1 for the amplitude of channel 3 (which has no slow rhythm of its own)
    own = run(signals(), channels="3").df["mi"].iloc[0]
    other = run(signals(), channels="3", pairing="Phase from one channel", phase_channel="1").df
    assert list(other["phase_channel"]) == [1] and other["mi"].iloc[0] > 10 * own
    try:
        run(signals(), pairing="Phase from one channel")
        raise AssertionError("a missing phase channel must be refused")
    except ValueError as e:
        assert "phase channel" in str(e)


def test_comodulogram_peaks_at_the_coupled_frequencies_and_window():
    x = signals(seconds=20.0)
    params = dict(channels="1", comodulogram=True, como_phase_from=2.0, como_phase_to=12.0, como_phase_step=2.0,
                  como_amp_from=20.0, como_amp_to=100.0, como_amp_step=20.0, como_amp_width=20.0)
    t = run(x, **params)
    view = plot_of(t)
    i, j = np.unravel_index(np.argmax(view.como[0]), view.como[0].shape)
    assert view.phase_freqs[i] == 6.0 and view.amp_freqs[j] in (40.0, 60.0)
    rows = run(x, rows="per frequency pair (comodulogram)", **params).df
    assert len(rows) == 6 * 5 and {"phase_hz", "amp_hz", "mi"} <= set(rows.columns)
    from nims.framework.graph.model import DataNode, ProcessorNode
    app, mw = main_window()
    d = mw.graph.add_node(DataNode())
    d.data = x
    node = mw.graph.add_node(ProcessorNode(NAME, params))
    mw.graph.connect(d, "out", node, "in")
    w = mw.open_viewer(node)
    try:
        assert _pump(app, lambda: w.view is not None and w.pair_combo.count() == 1)
        assert w.como.isVisibleTo(w) and w.image.image is not None and "MI" in w.info.text()
    finally:
        close(w, mw)
