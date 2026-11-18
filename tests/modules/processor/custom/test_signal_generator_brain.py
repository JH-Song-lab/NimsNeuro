"""Signal generator, brain states: states follow their order and shares."""
import numpy as np
from scipy import signal

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.modules.processor.custom import signal_generator as G
from nims.modlib.internal.synth import geometry, network
from nims.modlib.internal.synth.settings import LfpSettings

load_plugins()
SPEC = PROCESSORS[G.BLOCK_NAME]


def net_of(w: LfpSettings, duration: float, sid: int = 1, seed: int = 0) -> network.Network:
    """The network the block draws for the LFP signal with this id (same random numbers)."""
    return network.build(w, lambda *k: np.random.default_rng([seed, sid, *k]), duration)


QUIET_LFP = dict(rms_uv=0.0, theta_uv=0.0, gamma_uv=0.0, slow_uv=0.0, spindle_uv=0.0, sharp_uv=0.0, ripple_uv=0.0,
                 amp_spread_pct=0.0)
LINEAR32 = dict(n_channels=32, probe=geometry.LINEAR, pitch_um=50.0)


def test_brain_states_follow_their_order_and_shares():
    w = LfpSettings(active_pct=40.0, rest_pct=30.0, sleep_pct=30.0, bout_s=20.0)
    net = net_of(w, 3000.0)
    share = net.state.mean(axis=1)
    assert np.allclose(share, [0.4, 0.3, 0.3], atol=0.08), share
    dom = np.argmax(net.state, axis=0)
    runs = dom[np.r_[True, dom[1:] != dom[:-1]]]
    pairs = set(zip(runs[:-1].tolist(), runs[1:].tolist()))
    assert pairs <= {(0, 1), (1, 2), (2, 1), (1, 0)}, pairs                 # never awake ↔ asleep directly
    at = lambda times, row: np.interp(times, net.t, net.state[row])        # noqa: E731
    assert len(net.ripples) > 100 and np.all(at(net.ripples[:, 0], 0) < 0.8)            # (but in changes)
    assert np.all((net.ripples[:, 2] >= 150) & (net.ripples[:, 2] <= 220))
    assert len(net.spindles) > 20 and np.all(at(net.spindles[:, 0], 2) > 0.3)
    assert net.down[net.state[2] < 0.01].max() == 0 and net.down.max() > 0.9
    assert net.theta_env[net.state[0] < 0.01].max() < 0.05 and net.theta_env[net.state[0] > 0.99].mean() > 0.8
    assert np.all(net.firing[net.down > 0.9] < 0.15) and np.allclose(net.firing[net.state[2] < 1e-3], 1.0, atol=1e-3)
    assert len(net_of(LfpSettings(region=network.CTX, rest_pct=50.0), 300.0).ripples) == 0   # cortex: no ripples
    one = net_of(LfpSettings(), 60.0)                                        # active only (the default)
    assert np.allclose(one.state[0], 1.0) and len(one.ripples) == 0 and one.down.max() == 0
