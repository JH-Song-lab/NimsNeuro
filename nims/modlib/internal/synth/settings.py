"""Settings of the Signal generator's realistic signal kinds (one dataclass per kind; the models are in
the other synth modules, the rendering in kinds.py)."""
from __future__ import annotations

from dataclasses import dataclass

from nims.framework.core.params import param

from nims.modlib.internal.synth import network, peripheral

SPREAD_HELP = "Each channel gets its own size between (1 − this) and (1 + this) × the setting (0 = all the same)"
SAME_AS_FIRST = "With the first Nerve / muscle signal"


def spread(label: str = "Amplitude differs per channel (± %)", default: float = 0.0, **kw):
    return param(default, label=label, min=0.0, max=100.0, help=SPREAD_HELP, **kw)


@dataclass
class NeuronSettings:
    neurons: int = param(12, label="Neurons near the probe", min=1, max=500,
                         help="Placed at random beside and in front of the probe; each shows on the channels "
                              "near it, smaller on the farther ones")
    distant: int = param(200, label="Distant neurons (background)", min=0, max=5000,
                         help="Farther away: each below the noise, together the 'hash' of a real recording")
    max_dist_um: float = param(60.0, label="Farthest near neuron (µm)", min=10.0, max=500.0,
                               help="Near neurons sit 10 µm … this far in front of the probe")
    amplitude_uv: float = param(250.0, label="Amplitude at the cell (µV)", min=0.0,
                                help="Median trough right at a neuron (sizes vary ×÷1.4); a channel 10–60 µm "
                                     "away sees about 90–20 % of it")
    half_um: float = param(30.0, label="Half-amplitude distance (µm)", min=1.0, max=1000.0,
                           help="The trough halves at this distance from the cell, is 1/5 at twice it")
    narrow_pct: float = param(20.0, label="Narrow-spiking (interneurons) %", min=0.0, max=100.0,
                              help="Short spikes (trough-to-peak 0.25–0.4 ms) firing 2.5 × faster; the rest are "
                                   "broad pyramidal cells (0.55–0.9 ms)")
    rate_hz: float = param(4.0, label="Median firing rate (Hz)", min=0.0, max=200.0,
                           help="Each neuron's rate is drawn log-normally around this (most within ÷2 … ×2)")
    refractory_ms: float = param(2.0, label="Refractory period (ms)", min=0.5, max=50.0)
    burst_pct: float = param(30.0, label="Bursting pyramidal cells %", min=0.0, max=100.0,
                             help="Fire bursts of 2–4 spikes 4–7 ms apart, each spike smaller (×0.8) and wider")
    jitter_pct: float = param(8.0, label="Spike size variation (%)", min=0.0, max=50.0,
                              help="Standard deviation of each spike's amplitude")
    fluctuation_pct: float = param(30.0, label="Rate fluctuation (%)", min=0.0, max=200.0,
                                   help="Slow changes of the rates over seconds, mostly shared by all neurons "
                                        "(network state); 0 = steady")
    drift_um: float = param(0.0, label="Probe drift (µm)", min=0.0, max=500.0,
                            help="The probe slowly moves this far along its length (y) over the recording; "
                                 "the footprints move with it")
    respond_pct: float = param(0.0, label="Neurons responding to events (%)", min=0.0, max=100.0,
                               help="They fire 5–25 ms after each event of an Events signal's first label")
    follow_lfp: bool = param(True, label="Fire with the brain rhythms",
                             help="With an LFP background in the list: locked to theta (active), silent in the "
                                  "down states of sleep, bursting in sharp-wave ripples; in a brain region the "
                                  "cells sit in its cell layers")
    start_s: float = param(0.0, label="Start at (s)", min=0.0)
    stop_s: float = param(0.0, label="Stop at (s)", min=0.0, help="0 = until the end of the recording")


def _states(p) -> int:
    return sum(v > 0 for v in (p.active_pct, p.rest_pct, p.sleep_pct))


def _rest_or_sleep(p) -> bool:
    return p.rest_pct > 0 or p.sleep_pct > 0


@dataclass
class LfpSettings:
    region: str = param(network.GENERIC, label="Brain region", choices=network.REGIONS,
                        help="Where the probe is: decides how each rhythm changes along the probe and where "
                             "neurons (following the brain rhythms) sit")
    layer_pct: float = param(50.0, label="Cell layer at (% from the probe top)", min=0.0, max=100.0,
                             show=lambda p: p.region == network.HPC, help="The CA1 pyramidal layer")
    top_depth_um: float = param(100.0, label="Probe top below the brain surface (µm)", min=0.0, max=5000.0,
                                show=lambda p: p.region in (network.CTX, network.CTX_HPC))
    boundary_pct: float = param(45.0, label="Cortex ends at (% from the probe top)", min=5.0, max=95.0,
                                show=lambda p: p.region == network.CTX_HPC,
                                help="White matter there; the CA1 pyramidal layer 250 µm below it")
    active_pct: float = param(100.0, label="Active waking (%)", min=0.0, max=100.0,
                              help="Share of the time: theta, gamma, movement")
    rest_pct: float = param(0.0, label="Quiet rest (%)", min=0.0, max=100.0, help="Share of the time: sharp-wave ripples")
    sleep_pct: float = param(0.0, label="Slow-wave sleep (%)", min=0.0, max=100.0,
                             help="Share of the time: slow oscillation (up / down states), spindles")
    bout_s: float = param(20.0, label="State bouts (s, mean)", min=3.0, max=3600.0, show=lambda p: _states(p) > 1,
                          help="How long the brain stays in one state before it changes")
    rms_uv: float = param(40.0, label="Background RMS (µV)", min=0.0, help="0 = no broadband part")
    slope: float = param(1.5, label="Spectrum slope", min=0.0, max=3.0, decimals=2,
                         help="Power ∝ 1 / f^slope: 1 = pink, 2 = brown; a real LFP is about 1–2")
    corr_um: float = param(300.0, label="Correlation length (µm)", min=1.0, max=100000.0,
                           help="Channels closer than this look alike; far apart ones differ")
    theta_uv: float = param(30.0, label="Theta amplitude (µV)", min=0.0, help="Active waking; 0 = none")
    theta_hz: float = param(7.0, label="Theta frequency (Hz)", min=0.5, max=30.0, show=lambda p: p.theta_uv > 0,
                            help="It wanders ±0.6 Hz; its size waxes and wanes")
    theta_shift_deg: float = param(20.0, label="Theta phase shift (° per 100 µm)", min=-360.0, max=360.0,
                                   show=lambda p: p.theta_uv > 0 and p.region == network.GENERIC,
                                   help="Along the probe, downwards (a travelling wave)")
    gamma_uv: float = param(10.0, label="Gamma amplitude (µV)", min=0.0, help="Comes in bursts; 0 = none")
    gamma_hz: float = param(40.0, label="Gamma frequency (Hz)", min=15.0, max=200.0, show=lambda p: p.gamma_uv > 0,
                            help="It wanders ±4 Hz; its size varies over ~100 µm")
    gamma_locked: bool = param(True, label="Gamma strongest at the theta peak", show=lambda p: p.gamma_uv > 0,
                               help="Phase-amplitude coupling (Phase-amplitude coupling block finds it)")
    ripple_rate_hz: float = param(0.8, label="Ripples per second", min=0.0, max=5.0, show=_rest_or_sleep,
                                  help="In quiet rest (and up states of sleep)")
    sharp_uv: float = param(250.0, label="Sharp wave (µV)", min=0.0, show=_rest_or_sleep,
                            help="~50 ms deflection with each ripple (CA1: negative below the cell layer)")
    ripple_uv: float = param(60.0, label="Ripple amplitude (µV)", min=0.0, show=_rest_or_sleep,
                             help="150–220 Hz, 40–100 ms (CA1: only near the cell layer)")
    slow_uv: float = param(300.0, label="Slow oscillation (µV)", min=0.0, show=lambda p: p.sleep_pct > 0,
                           help="Deflection in each down state (neurons silent); 0 = none")
    slow_hz: float = param(0.8, label="Slow oscillation (Hz)", min=0.1, max=4.0, show=lambda p: p.sleep_pct > 0)
    spindle_uv: float = param(50.0, label="Spindle amplitude (µV)", min=0.0, show=lambda p: p.sleep_pct > 0,
                              help="11–15 Hz, 0.5–1.5 s; 0 = none")
    spindle_rate_hz: float = param(0.2, label="Spindles per second", min=0.0, max=2.0, show=lambda p: p.sleep_pct > 0)
    amp_spread_pct: float = spread(default=10.0)


@dataclass
class ElectrodeSettings:
    impedance_kohm: float = param(300.0, label="Impedance (kΩ, median)", min=0.1, max=100000.0,
                                  help="At 1 kHz; decides the channel's thermal noise, hum pick-up and gain")
    spread_pct: float = param(40.0, label="Impedance differs per channel (%)", min=0.0, max=500.0,
                              help="Log-normal: 40 % = most channels within ÷1.4 … ×1.4 of the median")
    broken: int = param(0, label="Broken contacts", min=0, max=256,
                        help="Random channels with 30 × the impedance: noisy, smaller and humming")
    amp_noise_uv: float = param(2.4, label="Amplifier noise (µV RMS)", min=0.0,
                                help="Added to the thermal noise √(4kTRB) of the impedance")
    hum_uv: float = param(5.0, label="Mains hum at the median impedance (µV)", min=0.0,
                          help="Pick-up grows with the channel's impedance; 0 = none")
    line_hz: float = param(60.0, label="Mains frequency (Hz)", choices=[50.0, 60.0], show=lambda p: p.hum_uv > 0)
    attenuate: bool = param(True, label="Higher impedance records smaller",
                            help="Scales everything else on the channel by Z_in / (Z_in + Z) (Z_in = 13 MΩ), "
                                 "wherever this signal is in the list")


@dataclass
class PeripheralSettings:
    source: str = param(peripheral.NERVE, label="Source", choices=[peripheral.NERVE, peripheral.MUSCLE])
    units: int = param(6, label="Units", min=1, max=200,
                       help="Recruited one after another as the movement grows; later ones are larger")
    amplitude_uv: float = param(40.0, label="Amplitude (µV)", min=0.0,
                                help="Typical trough on the nearest channel (units vary ×0.4 … ×1.6)")
    rate_hz: float = param(30.0, label="Peak firing rate (Hz)", min=0.0, max=300.0, help="At full movement")
    base_hz: float = param(1.0, label="Firing at rest (Hz)", min=0.0, max=50.0,
                           show=lambda p: p.source == peripheral.NERVE)
    velocity_m_s: float = param(30.0, label="Conduction velocity (m/s)", min=0.5, max=120.0,
                                show=lambda p: p.source == peripheral.NERVE,
                                help="Median; spikes reach channels farther along the nerve (y) later. "
                                     "Aα/β 30–70, Aδ 5–30, C fibres ~1 m/s")
    activity: str = param(peripheral.BOUTS, label="Movement", choices=peripheral.ACTIVITIES + [SAME_AS_FIRST])
    bout_s: float = param(2.0, label="Movement bouts (s, mean)", min=0.1, max=600.0,
                          show=lambda p: p.activity in (peripheral.BOUTS, peripheral.RHYTHMIC))
    pause_s: float = param(4.0, label="Pauses between bouts (s, mean)", min=0.1, max=600.0,
                           show=lambda p: p.activity in (peripheral.BOUTS, peripheral.RHYTHMIC))
    step_hz: float = param(1.5, label="Steps per second", min=0.1, max=20.0,
                           show=lambda p: p.activity == peripheral.RHYTHMIC)
    jitter_pct: float = param(8.0, label="Spike size variation (%)", min=0.0, max=50.0)
    start_s: float = param(0.0, label="Start at (s)", min=0.0)
    stop_s: float = param(0.0, label="Stop at (s)", min=0.0, help="0 = until the end of the recording")


@dataclass
class BodySettings:
    heart_uv: float = param(10.0, label="Heartbeat (µV)", min=0.0, help="ECG picked up by the electrodes; 0 = none")
    heart_bpm: float = param(300.0, label="Heart rate (beats / min)", min=10.0, max=1000.0,
                             show=lambda p: p.heart_uv > 0, help="Rat ~350, rabbit ~250, mouse ~600, human ~70")
    breath_uv: float = param(5.0, label="Breathing (µV)", min=0.0, help="0 = none")
    breath_per_min: float = param(60.0, label="Breaths / min", min=2.0, max=400.0, show=lambda p: p.breath_uv > 0)
    emg_uv: float = param(10.0, label="Muscle (EMG) during movement (µV RMS)", min=0.0,
                          help="20–500 Hz noise from nearby muscles while moving; 0 = none")
    motion_uv: float = param(100.0, label="Motion artifacts (µV)", min=0.0,
                             help="A jump and slow return when a movement starts, different on every channel")
    moving_hum_uv: float = param(0.0, label="Hum while moving (µV)", min=0.0,
                                 help="Extra mains hum during movement (swinging cables); 0 = none")
    line_hz: float = param(60.0, label="Mains frequency (Hz)", choices=[50.0, 60.0],
                           show=lambda p: p.moving_hum_uv > 0)
    moves_per_min: float = param(3.0, label="Movements per minute (if none)", min=0.0, max=120.0,
                                 help="Only when no other signal moves: Nerve / muscle units, or an LFP background "
                                      "with active waking")
    amp_spread_pct: float = spread("Size differs per channel (± %)", default=20.0)


@dataclass
class AmplifierSettings:
    highpass_hz: float = param(0.1, label="High-pass (Hz)", min=0.0, max=1000.0, decimals=3,
                               help="1st order, removes the electrode offset; 0 = DC-coupled")
    lowpass_hz: float = param(7500.0, label="Low-pass (Hz)", min=0.0, max=100000.0,
                              help="3rd-order Butterworth anti-alias filter (at most 0.45 × the sampling rate); "
                                   "0 = none")
    offset_mv: float = param(10.0, label="Electrode DC offset (± mV)", min=0.0, max=500.0,
                             help="Each channel its own fixed offset (seen only without a high-pass)")
    drift_uv: float = param(20.0, label="Baseline drift (µV per minute)", min=0.0,
                            help="Slow random wander of each channel: about this far after a minute")
    gain_spread_pct: float = param(1.0, label="Gain differs per channel (± %)", min=0.0, max=50.0)
    crosstalk_pct: float = param(0.5, label="Crosstalk to neighbours (%)", min=0.0, max=50.0,
                                 help="Of each channel into channels ± 1 (wires side by side)")
    range_mv: float = param(6.389, label="Input range (± mV)", min=0.0, max=10000.0, decimals=3,
                            help="Larger signals clip (saturate); 0 = no limit")
    bit_uv: float = param(0.195, label="ADC step (µV per bit)", min=0.0, max=1000.0, decimals=3,
                          help="Intan RHD: 0.195 µV; 0 = no quantisation")
