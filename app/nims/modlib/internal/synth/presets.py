"""Ready-made realistic recordings for the Signal generator ("+ Add signal → Realistic recording ▸").

Each preset is a set of signals plus the recording settings it needs (channels, sampling rate, probe):
  * Rodent cortex + hippocampus, waking ↔ sleep: a 32-channel linear probe through cortex into CA1;
    the brain changes between active waking (theta, gamma, movement), quiet rest (sharp-wave ripples)
    and slow-wave sleep (up / down states, spindles); neurons fire with it.
  * Rodent cortex: waking (gamma, little theta) and sleep (slow oscillation, spindles).
  * Rodent hippocampus CA1: waking (strong theta, theta-gamma coupling) and rest (sharp-wave ripples).
  * Peripheral nerve (rabbit leg): 16 channels along a nerve; nerve fibres and muscle units firing
    during stepping bouts, motion artifacts and hum while moving, like the Rabit_legspike recordings.
All of them add the measuring side: Electrodes (impedance noise, hum), a reference noise shared by all
channels, Body artifacts (heartbeat, breathing, EMG, motion) and the Amplifier / ADC chain.
"""
from __future__ import annotations

from nims.modlib.internal.synth import geometry, network, peripheral
from nims.modlib.internal.synth.settings import SAME_AS_FIRST

BRAIN_STATES = "Rodent cortex + hippocampus, waking ↔ sleep"
CORTEX = "Rodent cortex (waking / sleep)"
HIPPOCAMPUS = "Rodent hippocampus CA1 (waking / rest)"
NERVE = "Peripheral nerve (rabbit leg)"
PRESETS = [BRAIN_STATES, CORTEX, HIPPOCAMPUS, NERVE]

NOISE, PINK = "Noise", "Pink (1/f)"
REFERENCE = dict(color=PINK, rms_uv=3.0, common=True, amp_spread_pct=10.0)
BRAIN_BODY = dict(heart_uv=8.0, heart_bpm=350.0, breath_uv=4.0, breath_per_min=85.0, emg_uv=12.0, motion_uv=150.0)


def preset(name: str) -> tuple[dict, list[tuple[str, dict]]]:
    """(recording settings, [(signal kind, settings)]) of a preset."""
    if name == NERVE:
        rec = dict(n_channels=16, fs=30000.0, probe=geometry.LINEAR, pitch_um=500.0)
        return rec, [
            ("Electrodes", dict(impedance_kohm=20.0, spread_pct=50.0, hum_uv=8.0)),
            (NOISE, dict(REFERENCE, rms_uv=2.0)),
            ("Nerve / muscle units", dict(source=peripheral.NERVE, units=8, amplitude_uv=30.0, rate_hz=40.0,
                                          base_hz=0.5, velocity_m_s=40.0, activity=peripheral.RHYTHMIC,
                                          bout_s=3.0, pause_s=5.0, step_hz=1.2)),
            ("Nerve / muscle units", dict(source=peripheral.MUSCLE, units=4, amplitude_uv=25.0, rate_hz=25.0,
                                          activity=SAME_AS_FIRST)),
            ("Body artifacts", dict(heart_uv=4.0, heart_bpm=250.0, breath_uv=3.0, breath_per_min=50.0, emg_uv=8.0,
                                    motion_uv=250.0, moving_hum_uv=15.0)),
            ("Amplifier / ADC", {}),
        ]
    rec = dict(n_channels=32, fs=30000.0, probe=geometry.LINEAR, pitch_um=50.0)
    if name == CORTEX:
        lfp = dict(region=network.CTX, top_depth_um=100.0, active_pct=50.0, rest_pct=0.0, sleep_pct=50.0, bout_s=20.0,
                   rms_uv=35.0, theta_uv=10.0, gamma_uv=20.0, ripple_rate_hz=0.0, slow_uv=400.0,
                   spindle_uv=70.0)
        cells = dict(neurons=40, distant=250)
    elif name == HIPPOCAMPUS:
        rec["pitch_um"] = 25.0
        lfp = dict(region=network.HPC, layer_pct=40.0, active_pct=60.0, rest_pct=40.0, sleep_pct=0.0, bout_s=15.0,
                   rms_uv=35.0, theta_uv=200.0, gamma_uv=25.0, ripple_rate_hz=1.0, sharp_uv=400.0, ripple_uv=80.0)
        cells = dict(neurons=40, distant=250, burst_pct=40.0)
    else:
        lfp = dict(region=network.CTX_HPC, top_depth_um=100.0, boundary_pct=45.0, active_pct=45.0, rest_pct=25.0,
                   sleep_pct=30.0, bout_s=15.0, rms_uv=35.0, theta_uv=200.0, gamma_uv=20.0, ripple_rate_hz=1.0,
                   sharp_uv=300.0, ripple_uv=70.0, slow_uv=300.0, spindle_uv=50.0)
        cells = dict(neurons=48, distant=250)
    return rec, [("Electrodes", {}), (NOISE, REFERENCE), ("LFP background", lfp), ("Neurons", cells),
                 ("Body artifacts", BRAIN_BODY), ("Amplifier / ADC", {})]
