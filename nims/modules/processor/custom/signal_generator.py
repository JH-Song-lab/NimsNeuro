"""Block: Signal generator — a synthetic recording built like a function generator (no input).

On the block: the recording (channels, sampling rate, duration, random seed). In its window
(double-click the block): a list of signals, each added to the channels ticked for it. A channel is the
sum of the signals that are switched on for it.

  * Waveform (function generator): Sine, Square, Ramp / Triangle, Pulse or DC with frequency, amplitude
    (peak, peak-to-peak or RMS), offset, phase, duty cycle (square), symmetry (ramp: 50 % = triangle) and
    width / edge time (pulse). Square and pulse swing between offset ± amplitude. Modes:
      - Continuous;
      - AM / FM / PM: modulated by a sine, square, triangle or ramp at the modulation frequency (AM: the
        amplitude is the largest peak; 100 % depth goes down to 0);
      - Sweep: start → stop frequency over the sweep time, linear or logarithmic, then again;
      - Burst: N cycles every burst interval.
    "Start at" / "Stop at" switch it on for part of the recording; phase, sweeps and bursts count from
    "Start at".
  * Noise: Gaussian, white / pink (1/f) / brown (1/f²), RMS µV; each channel its own noise, or the same
    noise on all ticked channels.
  * Line noise: 50 / 60 Hz and its harmonics (harmonic k with amplitude / k, or all equal; those at or
    above Nyquist are skipped).
  * Spikes: 1–5 units per channel, firing at random (Poisson) with a refractory period. Units differ in
    size (largest = `amplitude` µV trough) and width, so clustering can split them. Optionally unit 1 fires
    a burst of 3 extra spikes ~8, 15 and 25 ms after each event that has a response (visible in a PSTH).
  * Events: every `interval` s (optional random jitter), labelled with one label or two alternating ones,
    stored as the recording's events (Events "From recording", Epochs, Stim artifact removal see them).
    After each event of the first label, on the ticked channels: an evoked response (negative peak at
    30 ms, positive at 80 ms; 0 µV = none) and a stimulus artifact (biphasic pulse; 0 µV = none).
  * Artifacts: `count` noise bursts or pops (jump and decay) at random times, on all ticked channels at
    once (like movement) or on each channel at its own times.
  Per channel (all of the above except Spikes; 0 = the same on every channel): the amplitude differs by
  up to ± %; a waveform's frequency too, and its phase can be random per channel or shift channel by
  channel (a travelling wave).

Realistic kinds (models in synth/, rendered by synth/kinds.py; "+ Add signal → Realistic recording ▸"
adds a whole preset from synth/presets.py and sets the recording for it):
  * Neurons: neurons around the probe (synth/neurons.py): each on the channels near it, smaller and later
    on farther ones; broad / narrow cells, log-normal rates, refractory period, bursts with shrinking
    spikes, slow rate fluctuation, drift, responses to events, distant neurons as background hash; with
    an LFP background they fire with its rhythms (theta phase, silent in down states, ripple bursts) and
    sit in its region's cell layers. The header lists every near neuron as ground truth.
  * LFP background: the brain (synth/network.py, synth/lfp.py): states over time (active waking, quiet
    rest, slow-wave sleep), spatially correlated 1/f, theta / gamma, sharp-wave ripples, slow
    oscillation and spindles, each with its depth profile in the chosen region (generic, CA1, cortex,
    cortex over hippocampus).
  * Nerve / muscle units: nerve fibres (four-phase spikes, conduction along the nerve) or motor units,
    recruited by a movement pattern (synth/peripheral.py).
  * Body artifacts: heartbeat, breathing, EMG and motion artifacts with the movement, hum while moving
    (synth/body.py).
  * Electrodes: each contact's impedance → thermal + amplifier noise, hum pick-up, gain; broken contacts
    (synth/electrodes.py). Amplifier / ADC: crosstalk, DC offset and drift, hardware filters, gain,
    clipping and bits (synth/chain.py). Both change what the other signals made, so they run after all
    others (Electrodes, then Amplifier) wherever they are in the list; an Amplifier's preview shows the
    other signals through it.
  Neurons, LFP background and Nerve / muscle units use the recording's probe layout (synth/geometry.py).

The list is stored as JSON text in the hidden `signals` parameter (see parse_signals / format_signals).
The same settings and seed always give the same signal. Each signal draws its own random numbers (keyed
by its number `id`, which stays when other signals are added or removed), so adding, removing or
switching one signal leaves the others unchanged. Time starts at 0 s.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass

import numpy as np

from nims.framework.core.params import from_dict, param, to_dict
from nims.framework.core.registry import processor
from nims.framework.core.warnings import warn
from nims.framework.datatype import SignalData

from nims.modlib.internal.synth import geometry, kinds, presets, processes
from nims.modlib.internal.synth.settings import (SPREAD_HELP, AmplifierSettings, BodySettings, ElectrodeSettings, LfpSettings,  # noqa: F401
                             NeuronSettings, PeripheralSettings)
from nims.modlib.internal.synth.settings import spread as _spread

BLOCK_NAME = "Signal generator"
MAX_SAMPLES = 200_000_000              # channels × samples (800 MB of float32)
CHUNK = 1 << 20                        # samples computed at once for periodic signals

SINE, SQUARE, RAMP, PULSE, DC = "Sine", "Square", "Ramp / Triangle", "Pulse", "DC"
SHAPES = [SINE, SQUARE, RAMP, PULSE, DC]
TRIANGLE, RAMP_UP, RAMP_DOWN = "Triangle", "Ramp up", "Ramp down"
MOD_SHAPES = [SINE, SQUARE, TRIANGLE, RAMP_UP, RAMP_DOWN]
PEAK, PEAK_TO_PEAK, RMS = "peak", "peak-to-peak", "RMS"
CONTINUOUS, AM, FM, PM = "Continuous", "AM (amplitude modulation)", "FM (frequency modulation)", "PM (phase modulation)"
SWEEP, BURST = "Sweep", "Burst"
MODES = [CONTINUOUS, AM, FM, PM, SWEEP, BURST]
LINEAR, LOG = "Linear", "Logarithmic"
WHITE, PINK, BROWN = "White", "Pink (1/f)", "Brown (1/f²)"
NOISE_BURST, POP = "Noise burst", "Pop (jump and decay)"
PHASE_SAME, PHASE_RANDOM, PHASE_STEP = "Same on every channel", "Random per channel", "Shifts channel by channel"

UNIT_SIZE = (1.0, 0.75, 0.55, 0.4, 0.3)
UNIT_WIDTH = (1.0, 1.4, 0.8, 1.7, 1.15)
BURST_S = (0.008, 0.015, 0.025)        # extra spikes of unit 1 after each event with a response


def _modulated(p) -> bool:
    return p.shape != DC and p.mode in (AM, FM, PM)


@dataclass
class WaveformSettings:
    shape: str = param(SINE, label="Waveform", choices=SHAPES)
    freq_hz: float = param(10.0, label="Frequency (Hz)", min=0.0, show=lambda p: p.shape != DC and p.mode != SWEEP)
    amplitude: float = param(50.0, label="Amplitude (µV)", min=0.0, show=lambda p: p.shape != DC)
    amplitude_unit: str = param(PEAK, label="Amplitude is", choices=[PEAK, PEAK_TO_PEAK, RMS],
                                show=lambda p: p.shape != DC,
                                help="peak = from the offset to the top; RMS of the waveform without offset")
    offset_uv: float = param(0.0, label="Offset (µV)", help="Added to the waveform; the level of a DC signal")
    phase_deg: float = param(0.0, label="Phase (°)", min=-360.0, max=360.0, show=lambda p: p.shape != DC,
                             help="Where in its cycle the waveform starts (at 'Start at')")
    duty_pct: float = param(50.0, label="Duty cycle (%)", min=0.1, max=99.9, show=lambda p: p.shape == SQUARE,
                            help="Part of each cycle at the high level")
    symmetry_pct: float = param(50.0, label="Symmetry (%)", min=0.0, max=100.0, show=lambda p: p.shape == RAMP,
                                help="Rising part of each cycle: 100 = rising sawtooth, 50 = triangle, "
                                     "0 = falling sawtooth")
    width_ms: float = param(10.0, label="Pulse width (ms)", min=0.0, show=lambda p: p.shape == PULSE,
                            help="Time at the high level (between the middles of the edges)")
    edge_ms: float = param(0.0, label="Edge time (ms)", min=0.0, show=lambda p: p.shape == PULSE,
                           help="Rise and fall time (0 = sharp)")
    mode: str = param(CONTINUOUS, label="Mode", choices=MODES, show=lambda p: p.shape != DC)
    mod_shape: str = param(SINE, label="Modulating shape", choices=MOD_SHAPES, show=_modulated)
    mod_hz: float = param(1.0, label="Modulation frequency (Hz)", min=0.0, show=_modulated)
    am_depth_pct: float = param(100.0, label="AM depth (%)", min=0.0, max=100.0,
                                show=lambda p: p.shape != DC and p.mode == AM,
                                help="100 % = the amplitude goes down to 0; 0 % = no modulation")
    fm_dev_hz: float = param(5.0, label="FM deviation (Hz)", min=0.0, show=lambda p: p.shape != DC and p.mode == FM,
                             help="The frequency swings this far above and below its setting")
    pm_dev_deg: float = param(90.0, label="PM deviation (°)", min=0.0, max=360.0,
                              show=lambda p: p.shape != DC and p.mode == PM)
    sweep_from_hz: float = param(1.0, label="Start frequency (Hz)", min=0.0,
                                 show=lambda p: p.shape != DC and p.mode == SWEEP)
    sweep_to_hz: float = param(100.0, label="Stop frequency (Hz)", min=0.0,
                               show=lambda p: p.shape != DC and p.mode == SWEEP)
    sweep_s: float = param(1.0, label="Sweep time (s)", min=0.001, show=lambda p: p.shape != DC and p.mode == SWEEP,
                           help="One sweep takes this long; then it starts again")
    sweep_spacing: str = param(LINEAR, label="Sweep spacing", choices=[LINEAR, LOG],
                               show=lambda p: p.shape != DC and p.mode == SWEEP)
    burst_cycles: int = param(3, label="Cycles per burst", min=1, max=100000,
                              show=lambda p: p.shape != DC and p.mode == BURST)
    burst_interval_s: float = param(1.0, label="Burst interval (s)", min=0.0001,
                                    show=lambda p: p.shape != DC and p.mode == BURST,
                                    help="A burst starts every … s (from 'Start at')")
    start_s: float = param(0.0, label="Start at (s)", min=0.0)
    stop_s: float = param(0.0, label="Stop at (s)", min=0.0, help="0 = until the end of the recording")
    freq_spread_pct: float = _spread("Frequency differs per channel (± %)", show=lambda p: p.shape != DC)
    amp_spread_pct: float = _spread()
    phase_across: str = param(PHASE_SAME, label="Phase across channels", choices=[PHASE_SAME, PHASE_RANDOM, PHASE_STEP],
                              show=lambda p: p.shape != DC,
                              help="Shifts channel by channel: each next ticked channel lags by the phase step "
                                   "(a travelling wave)")
    phase_step_deg: float = param(30.0, label="Phase step per channel (°)", min=-360.0, max=360.0,
                                  show=lambda p: p.shape != DC and p.phase_across == PHASE_STEP)


@dataclass
class NoiseSettings:
    color: str = param(WHITE, label="Colour", choices=[WHITE, PINK, BROWN],
                       help="White: flat spectrum; pink: power 1/f; brown: power 1/f² (slow drift)")
    rms_uv: float = param(10.0, label="RMS (µV)", min=0.0)
    common: bool = param(False, label="Same noise on every channel",
                         help="Off: each channel gets its own noise; on: one noise on all ticked channels "
                              "(Re-reference removes it)")
    start_s: float = param(0.0, label="Start at (s)", min=0.0)
    stop_s: float = param(0.0, label="Stop at (s)", min=0.0, help="0 = until the end of the recording")
    amp_spread_pct: float = _spread("RMS differs per channel (± %)")


@dataclass
class LineNoiseSettings:
    freq_hz: float = param(60.0, label="Line frequency (Hz)", choices=[50.0, 60.0])
    harmonics: int = param(3, label="Harmonics", min=1, max=40, help="1 = only the base frequency")
    amplitude_uv: float = param(20.0, label="Amplitude (µV)", min=0.0, help="Peak of the base frequency")
    falloff: bool = param(True, label="Harmonics weaker (1/k)",
                          help="On: harmonic k has amplitude / k; off: all the same amplitude")
    start_s: float = param(0.0, label="Start at (s)", min=0.0)
    stop_s: float = param(0.0, label="Stop at (s)", min=0.0, help="0 = until the end of the recording")
    amp_spread_pct: float = _spread()


@dataclass
class SpikeSettings:
    units: int = param(2, label="Units per channel", min=1, max=len(UNIT_SIZE),
                       help="Unit 1 is the largest; each next one is smaller and has another width")
    rate_hz: float = param(5.0, label="Rate per unit (Hz)", min=0.0, max=500.0)
    amplitude_uv: float = param(100.0, label="Amplitude (µV)", min=0.0, help="Trough of the largest unit (negative)")
    refractory_ms: float = param(2.0, label="Refractory period (ms)", min=0.0, max=100.0,
                                 help="No two spikes of a unit closer than this")
    burst_after_events: bool = param(False, label="Burst after stimulus events",
                                     help="Unit 1 fires 3 extra spikes ~8, 15 and 25 ms after each event of an "
                                          "Events signal's first label")
    start_s: float = param(0.0, label="Start at (s)", min=0.0)
    stop_s: float = param(0.0, label="Stop at (s)", min=0.0, help="0 = until the end of the recording")


@dataclass
class EventSettings:
    label: str = param("stim", label="Label")
    alternate: bool = param(False, label="Alternate with a second label",
                            help="Every second event gets the second label (no response after it)")
    label2: str = param("sham", label="Second label", show=lambda p: p.alternate)
    interval_s: float = param(1.0, label="Interval (s)", min=0.001)
    first_s: float = param(1.0, label="First event at (s)", min=0.0)
    stop_s: float = param(0.0, label="No events after (s)", min=0.0, help="0 = until the end of the recording")
    jitter_ms: float = param(0.0, label="Jitter (± ms)", min=0.0,
                             help="Each event moves by a random amount up to ± this")
    evoked_uv: float = param(30.0, label="Evoked response (µV)", min=0.0,
                             help="After each first-label event: negative peak at 30 ms, positive at 80 ms "
                                  "(0 = none)")
    artifact_uv: float = param(0.0, label="Stimulus artifact (µV)", min=0.0,
                               help="Biphasic pulse at each first-label event (0 = none)")
    amp_spread_pct: float = _spread("Response differs per channel (± %)",
                                    show=lambda p: p.evoked_uv > 0 or p.artifact_uv > 0)


@dataclass
class ArtifactSettings:
    shape: str = param(NOISE_BURST, label="Shape", choices=[NOISE_BURST, POP])
    count: int = param(3, label="Count", min=1, max=1000)
    length_ms: float = param(50.0, label="Length (ms)", min=0.1)
    amplitude_uv: float = param(500.0, label="Amplitude (µV)", min=0.0)
    common: bool = param(True, label="Same times on every channel",
                         help="On: all ticked channels at once (like movement); off: each channel at its own "
                              "random times")
    amp_spread_pct: float = _spread()


WAVEFORM, NOISE, LINE, SPIKES, EVENTS, ARTIFACTS = "Waveform", "Noise", "Line noise", "Spikes", "Events", "Artifacts"
NEURONS, LFP_BG, ELECTRODES = kinds.NEURONS, kinds.LFP_BG, kinds.ELECTRODES
PERIPHERAL, BODY, AMPLIFIER = kinds.PERIPHERAL, kinds.BODY, kinds.AMPLIFIER
SPATIAL = kinds.SPATIAL                # use the probe layout
REALISTIC = (NEURONS, LFP_BG, ELECTRODES, PERIPHERAL, BODY, AMPLIFIER)
KINDS: dict[str, type] = {WAVEFORM: WaveformSettings, NOISE: NoiseSettings, LINE: LineNoiseSettings,
                          SPIKES: SpikeSettings, EVENTS: EventSettings, ARTIFACTS: ArtifactSettings,
                          NEURONS: NeuronSettings, LFP_BG: LfpSettings, ELECTRODES: ElectrodeSettings,
                          PERIPHERAL: PeripheralSettings, BODY: BodySettings, AMPLIFIER: AmplifierSettings}


@dataclass
class Signal:
    """One signal of the list: what it is, its settings, and the channels it is added to (None = all)."""
    kind: str
    settings: object
    channels: list[int] | None = None
    on: bool = True
    id: int = 1


def new_signal(kind: str, signals: list[Signal] = (), **settings) -> Signal:
    """A signal with default settings and the next free id."""
    sid = max((s.id for s in signals), default=0) + 1
    return Signal(kind, KINDS[kind](**settings), None, True, sid)


def format_signals(signals: list[Signal]) -> str:
    return json.dumps([{"id": s.id, "kind": s.kind, "on": bool(s.on),
                        "channels": "all" if s.channels is None else [int(c) for c in s.channels],
                        "settings": to_dict(s.settings)} for s in signals], ensure_ascii=False)


def parse_signals(text: str, strict: bool = False) -> list[Signal]:
    """The stored JSON text -> signals (unknown kinds / broken entries are skipped unless strict)."""
    try:
        raw = json.loads(text) if str(text or "").strip() else []
        if not isinstance(raw, list):
            raise ValueError("not a list")
    except ValueError as e:
        if strict:
            raise ValueError(f"{BLOCK_NAME}: the signal list cannot be read ({e}); add the signals again.") from e
        return []
    out = []
    for d in raw:
        try:
            kind = d["kind"]
            ch = d.get("channels", "all")
            out.append(Signal(kind, from_dict(KINDS[kind], d.get("settings") or {}),
                              None if ch == "all" else [int(c) for c in ch], bool(d.get("on", True)), int(d["id"])))
        except (KeyError, TypeError, ValueError) as e:
            if strict:
                raise ValueError(f"{BLOCK_NAME}: a signal in the list cannot be read ({e}).") from e
    return out


DEFAULT_SIGNALS = format_signals([new_signal(WAVEFORM)])
PRESETS = presets.PRESETS


def preset_signals(name: str, signals: list[Signal] = ()) -> tuple[dict, list[Signal]]:
    """(recording settings, new signals) of a realistic preset (synth/presets.py), numbered after `signals`."""
    rec, specs = presets.preset(name)
    out: list[Signal] = []
    for kind, kw in specs:
        out.append(new_signal(kind, list(signals) + out, **kw))
    return rec, out


@dataclass
class SignalGeneratorParams:
    n_channels: int = param(4, label="Channels", min=1, max=256)
    fs: float = param(30000.0, label="Sampling rate (Hz)", min=1.0, decimals=1)
    duration: float = param(10.0, label="Duration (s)", min=0.01, max=3600.0, decimals=3)
    seed: int = param(0, label="Random seed", min=0, max=2 ** 31 - 1,
                      help="Same seed = same signal; another seed = another random draw")
    probe: str = param(geometry.AUTO_GRID, label="Probe layout", choices=geometry.GEOMETRIES,
                       help="Where the channels sit: Neurons and LFP background depend on it (the other signals "
                            "do not). Make the same layout in the Probe editor to see it in the views.")
    pitch_um: float = param(50.0, label="Contact spacing (µm)", min=1.0, max=1000.0,
                            show=lambda p: p.probe in geometry.GENERATED,
                            help="Between neighbouring contacts (built-in probe layouts have their own)")
    signals: str = param(DEFAULT_SIGNALS, label="Signals", hidden=True,
                         help="The signals and their channels (edited in the block's window)")


# names / summaries (block face, window list) ------------------------------------------------------
def ids_text(ids: list[int]) -> str:
    """[1, 2, 3, 4, 7] -> "1-4, 7"."""
    ids = sorted(set(int(c) for c in ids))
    parts, i = [], 0
    while i < len(ids):
        j = i
        while j + 1 < len(ids) and ids[j + 1] == ids[j] + 1:
            j += 1
        parts.append(f"{ids[i]}-{ids[j]}" if j - i >= 2 else ", ".join(map(str, ids[i:j + 1])))
        i = j + 1
    return ", ".join(parts)


def channels_text(s: Signal) -> str:
    if s.channels is None:
        return "all channels"
    return f"ch {ids_text(s.channels)}" if s.channels else "no channel"


def title(s: Signal) -> str:
    """ "Sine", "Square · AM", "Noise", …"""
    if s.kind != WAVEFORM:
        return s.kind
    w = s.settings
    return w.shape if w.shape == DC or w.mode == CONTINUOUS else f"{w.shape} · {w.mode.split()[0]}"


def summary(s: Signal) -> str:
    """Short settings text: "10 Hz 50 µV", "white 10 µV RMS", …"""
    w = s.settings
    if s.kind == WAVEFORM:
        if w.shape == DC:
            return f"{w.offset_uv:g} µV"
        amp = f"{w.amplitude:g} µV" + {PEAK: "", PEAK_TO_PEAK: " pp", RMS: " RMS"}[w.amplitude_unit]
        if w.mode == SWEEP:
            return f"{w.sweep_from_hz:g}→{w.sweep_to_hz:g} Hz in {w.sweep_s:g} s, {amp}"
        text = f"{w.freq_hz:g} Hz {amp}"
        if w.mode == BURST:
            text += f", {w.burst_cycles} cycles every {w.burst_interval_s:g} s"
        elif w.mode != CONTINUOUS:
            text += f", by {w.mod_hz:g} Hz"
        return text + (", varies per channel" if _varies(w) else "")
    spread = f", ±{w.amp_spread_pct:g} % per channel" if getattr(w, "amp_spread_pct", 0) > 0 else ""
    if s.kind == NOISE:
        return f"{w.color.split()[0].lower()} {w.rms_uv:g} µV RMS" + (", same on all" if w.common else "") + spread
    if s.kind == LINE:
        return f"{w.freq_hz:g} Hz ×{w.harmonics} {w.amplitude_uv:g} µV" + spread
    if s.kind == SPIKES:
        return f"{w.units} unit{'s' if w.units != 1 else ''} × {w.rate_hz:g} Hz, {w.amplitude_uv:g} µV"
    if s.kind == EVENTS:
        labels = f"{w.label} / {w.label2}" if w.alternate else w.label
        return f"{labels} every {w.interval_s:g} s" + spread
    if s.kind == ARTIFACTS:
        return f"{w.count} × {w.amplitude_uv:g} µV {w.shape.split()[0].lower()}" + spread
    if s.kind in REALISTIC:
        return kinds.summary(s.kind, w)
    return ""


def describe(p: SignalGeneratorParams) -> list[tuple[str, str]]:
    lines = [(title(s), f"{summary(s)} · {channels_text(s)}") for s in parse_signals(p.signals) if s.on]
    return lines or [("signals", "none (flat)")]


# rendering ---------------------------------------------------------------------------------------
class _Out:
    """Samples [lo, hi) of some channels: signals add into it by channel id and global sample index."""

    def __init__(self, channels: list[int], lo: int, hi: int):
        self.row = {c: i for i, c in enumerate(channels)}
        self.lo, self.hi = lo, hi
        self.data = np.zeros((len(channels), hi - lo), np.float32)

    def add(self, chans, start: int, values: np.ndarray):
        """Add `values` (sample `start` onwards) to these channels, as far as they overlap [lo, hi)."""
        a, b = max(start, self.lo), min(start + len(values), self.hi)
        if a < b:
            for c in chans:
                self.data[self.row[c], a - self.lo:b - self.lo] += values[a - start:b - start]

    def add_at(self, chans, starts: np.ndarray, wave: np.ndarray):
        """Add `wave` starting at each sample index in `starts` (parts outside [lo, hi) are cut off)."""
        # (no np.add.at: numpy 2.5 can write NaN with it on float32 rows)
        k = len(wave)
        starts = starts[(starts > self.lo - k) & (starts < self.hi)]
        inside = (starts >= self.lo) & (starts + k <= self.hi)
        inner, counts = np.unique(starts[inside] - self.lo, return_counts=True)
        edge = starts[~inside]
        for c in chans:
            row = self.data[self.row[c]]
            if len(inner) <= k:                         # few waveforms: one slice each
                for st, n in zip(inner, counts):
                    row[st:st + k] += n * wave
            else:                                       # many: one sample of every waveform at a time
                for j in range(k):                      # (unique starts: no index twice)
                    row[inner + j] += counts * wave[j]
            for st in edge:
                self.add([c], int(st), wave)

    def add_waves(self, chans, starts: np.ndarray, amps: np.ndarray, waves: np.ndarray):
        """Add amps[i] × waves (one row per channel of `chans`) starting at each sample index starts[i]."""
        k = waves.shape[1]
        keep = (starts > self.lo - k) & (starts < self.hi)
        starts, amps = starts[keep], amps[keep]
        if not len(starts):
            return
        starts, inv = np.unique(starts, return_inverse=True)        # (two spikes in one sample: add up)
        amps = np.bincount(inv.ravel(), weights=amps, minlength=len(starts))
        rows = np.array([self.row[c] for c in chans])
        inside = (starts >= self.lo) & (starts + k <= self.hi)
        st, am = starts[inside] - self.lo, amps[inside]
        w32 = waves.astype(np.float32)
        if len(st) <= k:                                # few spikes: one slice each
            for s0, a0 in zip(st, am):
                self.data[rows, s0:s0 + k] += np.float32(a0) * w32
        else:                                           # many: one sample of every spike at a time
            for j in range(k):
                self.data[rows[:, None], (st + j)[None, :]] += w32[:, j:j + 1] * am[None, :].astype(np.float32)
        for s0, a0 in zip(starts[~inside], amps[~inside]):
            for r, c in enumerate(chans):
                self.add([c], int(s0), a0 * waves[r])


@dataclass
class _Ctx:
    fs: float
    n: int                           # samples of the whole recording
    seed: int
    stim: np.ndarray                 # times of the events with a response (all Events signals)
    counts: dict
    n_ch: int = 1
    probe: str = geometry.AUTO_GRID
    pitch: float = 50.0
    info: dict = dataclasses.field(default_factory=dict)       # → header["generated"]
    signals: list = dataclasses.field(default_factory=list)    # all signals (shared brain / movement)
    cache: dict = dataclasses.field(default_factory=dict)      # things computed once per render
    block: str = BLOCK_NAME
    _pos: tuple | None = None

    @staticmethod
    def fail(k: int, s: Signal, text: str):
        _fail(k, s, text)

    def rng(self, s: Signal, *key) -> np.random.Generator:
        """Random numbers of one signal (and channel / unit): independent of the other signals."""
        return np.random.default_rng([self.seed, s.id, *key])

    def full(self, s: Signal) -> list[int]:
        """All channels the signal is added to (not just the ones being computed)."""
        if s.channels is None:
            return list(range(1, self.n_ch + 1))
        return sorted({int(c) for c in s.channels if 1 <= c <= self.n_ch})

    def positions(self) -> tuple[np.ndarray, list[int]]:
        """((n_ch, 2) µm positions, channels without one) of the probe layout."""
        if self._pos is None:
            self._pos = geometry.positions(self.probe, self.n_ch, self.pitch)
        return self._pos

    def factors(self, s: Signal, chans, pct: float) -> dict:
        """{channel: amplitude factor in 1 ± pct %} (each channel its own, the same in every computation)."""
        return dict(zip(chans, processes.factors([self.rng(s, 9, c) for c in chans], pct)))

    def span(self, settings) -> tuple[int, int]:
        """Samples [a, b) where a signal with Start at / Stop at is on."""
        a = int(round(settings.start_s * self.fs))
        b = int(round(settings.stop_s * self.fs)) if settings.stop_s > 0 else self.n
        return min(a, self.n), min(b, self.n)


def _fail(k: int, s: Signal, text: str):
    raise ValueError(f"{BLOCK_NAME}: signal {k} ({title(s)}): {text}")


def _base(cycles: np.ndarray, shape: str, duty=0.5, symmetry=0.5, width=0.5, edge=0.0) -> np.ndarray:
    """A waveform between -1 and 1 at `cycles` (cycle count; phase 0 = rising through the middle, or the
    rising edge). duty / symmetry / width / edge are fractions of one cycle."""
    if shape == SINE:
        return np.sin(2 * np.pi * cycles)
    frac = np.mod(cycles, 1.0)
    if shape == SQUARE:
        return np.where(frac < duty, 1.0, -1.0)
    if shape in (RAMP, TRIANGLE, RAMP_UP, RAMP_DOWN):
        s = {TRIANGLE: 0.5, RAMP_UP: 1.0, RAMP_DOWN: 0.0}.get(shape, symmetry)
        u = np.mod(frac + (s / 2 if s > 0 else 0.5), 1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(u < s, -1 + 2 * u / max(s, 1e-12), 1 - 2 * (u - s) / max(1 - s, 1e-12))
    if shape == PULSE:
        if edge <= 0:
            return np.where(frac < width, 1.0, -1.0)
        x = np.mod(frac + edge / 2, 1.0) - edge / 2
        level = np.minimum(np.clip((x + edge / 2) / edge, 0, 1), np.clip((width + edge / 2 - x) / edge, 0, 1))
        return 2 * level - 1
    return np.zeros_like(frac)


def _pulse_fractions(w: WaveformSettings, f: float) -> tuple[float, float]:
    return w.width_ms * 1e-3 * f, w.edge_ms * 1e-3 * f


def _peak(w: WaveformSettings, f: float) -> float:
    """The amplitude setting as the peak of the plain waveform."""
    if w.amplitude_unit == PEAK_TO_PEAK:
        return w.amplitude / 2
    if w.amplitude_unit == RMS:
        width, edge = _pulse_fractions(w, f)
        one = _base(np.arange(4096) / 4096, w.shape, w.duty_pct / 100, w.symmetry_pct / 100, width, edge)
        return w.amplitude / (float(np.sqrt(np.mean(one ** 2))) or 1.0)
    return w.amplitude


def _check_waveform(k: int, s: Signal, fs: float):
    w = s.settings
    nyq = fs / 2

    def below(name, f):
        if f >= nyq:
            _fail(k, s, f"{name} {f:g} Hz must be below Nyquist ({nyq:g} Hz). Lower it or raise the sampling rate.")
    if w.shape == DC:
        return
    if w.mode == SWEEP:
        below("start frequency", w.sweep_from_hz)
        below("stop frequency", w.sweep_to_hz)
        if w.sweep_spacing == LOG and min(w.sweep_from_hz, w.sweep_to_hz) <= 0:
            _fail(k, s, "a logarithmic sweep needs start and stop frequencies above 0 Hz.")
        f = w.sweep_from_hz
    else:
        f = w.freq_hz
        below("frequency", f + (w.fm_dev_hz if w.mode == FM else 0.0))
    if w.mode in (AM, FM, PM):
        below("modulation frequency", w.mod_hz)
    if w.mode == FM and w.fm_dev_hz > w.freq_hz:
        _fail(k, s, f"the FM deviation ({w.fm_dev_hz:g} Hz) must not be larger than the frequency ({w.freq_hz:g} Hz).")
    if w.mode == BURST:
        if f <= 0:
            _fail(k, s, "a burst needs a frequency above 0 Hz.")
        if w.burst_cycles / f > w.burst_interval_s + 1e-12:
            _fail(k, s, f"{w.burst_cycles} cycles at {f:g} Hz take {w.burst_cycles / f:g} s, longer than the burst "
                        f"interval ({w.burst_interval_s:g} s).")
    if w.shape == PULSE and f > 0:
        width, edge = _pulse_fractions(w, f)
        if width + edge > 1:
            _fail(k, s, f"pulse width + edge time ({w.width_ms + w.edge_ms:g} ms) must be shorter than one period "
                        f"({1e3 / f:g} ms at {f:g} Hz).")


def _waveform(w: WaveformSettings, fs: float, i0: int, m: int) -> np.ndarray:
    """Samples i0 .. i0 + m of a waveform signal, counted from its 'Start at'."""
    tau = (i0 + np.arange(m)) / fs
    if w.shape == DC:
        return np.full(m, w.offset_uv)
    phase0 = w.phase_deg / 360.0
    f = w.sweep_from_hz if w.mode == SWEEP else w.freq_hz
    mod = _base(w.mod_hz * tau, w.mod_shape) if w.mode in (AM, FM, PM) else None
    on = None
    if w.mode == SWEEP:
        T, f0, f1 = w.sweep_s, w.sweep_from_hz, w.sweep_to_hz
        u = np.mod(tau, T)
        if w.sweep_spacing == LOG and f0 != f1:
            r = np.log(f1 / f0)
            cycles = f0 * T / r * np.expm1(r * u / T)
        else:
            cycles = f0 * u + (f1 - f0) * u ** 2 / (2 * T)
    elif w.mode == FM:
        # cycles = ∫ (f + dev·mod) dt: the integral of the modulating shape, exact for the sine
        if w.mod_shape == SINE and w.mod_hz > 0:
            cycles = f * tau + w.fm_dev_hz * (1 - np.cos(2 * np.pi * w.mod_hz * tau)) / (2 * np.pi * w.mod_hz)
        else:
            cycles = f * tau + w.fm_dev_hz * _integral(w.mod_shape, w.mod_hz, tau)
    elif w.mode == BURST:
        u = np.mod(tau, w.burst_interval_s)
        on = u < w.burst_cycles / f
        cycles = f * u
    else:
        cycles = f * tau
    cycles = cycles + phase0
    if w.mode == PM:
        cycles = cycles + w.pm_dev_deg / 360.0 * mod
    width, edge = _pulse_fractions(w, f)
    y = _base(cycles, w.shape, w.duty_pct / 100, w.symmetry_pct / 100, width, edge) * _peak(w, f)
    if w.mode == AM:
        d = w.am_depth_pct / 100
        y *= (1 + d * mod) / (1 + d)
    if on is not None:
        y[~on] = 0.0
    return y + w.offset_uv


def _integral(shape: str, f: float, tau: np.ndarray) -> np.ndarray:
    """∫0^tau of a modulating shape at f Hz (by whole cycles + a fine table of one cycle)."""
    if f <= 0:
        return _base(np.zeros(1), shape)[0] * tau
    table_n = 4096
    one = _base(np.arange(table_n) / table_n, shape)
    cum = np.concatenate([[0.0], np.cumsum(one)]) / table_n / f       # ∫ over the first j/table_n of a cycle
    c = f * tau
    whole = np.floor(c)
    return whole * cum[-1] + np.interp(c - whole, np.arange(table_n + 1) / table_n, cum)


def _periodic(out: _Out, chans, a: int, b: int, fn):
    """Add fn(i0, m) (samples i0.. counted from a) over [a, b) ∩ [lo, hi), in chunks."""
    s, e = max(a, out.lo), min(b, out.hi)
    for c0 in range(s, e, CHUNK):
        m = min(CHUNK, e - c0)
        out.add(chans, c0, fn(c0 - a, m))


def _varies(w: WaveformSettings) -> bool:
    return w.amp_spread_pct > 0 or (w.shape != DC and (w.freq_spread_pct > 0 or w.phase_across != PHASE_SAME))


def _channel_waveform(w: WaveformSettings, ctx: _Ctx, s: Signal, c: int) -> WaveformSettings:
    """The waveform's settings on channel c (its own frequency, amplitude and phase)."""
    uf, ua, up = ctx.rng(s, 5, c).uniform(-1.0, 1.0, 3)
    f = 1.0 + w.freq_spread_pct / 100.0 * uf if w.shape != DC else 1.0
    a = 1.0 + w.amp_spread_pct / 100.0 * ua
    phase = w.phase_deg
    if w.phase_across == PHASE_RANDOM:
        phase += 180.0 * (up + 1.0)
    elif w.phase_across == PHASE_STEP:
        phase += w.phase_step_deg * ctx.full(s).index(c)
    return dataclasses.replace(w, freq_hz=w.freq_hz * f, sweep_from_hz=w.sweep_from_hz * f,
                               sweep_to_hz=w.sweep_to_hz * f, fm_dev_hz=w.fm_dev_hz * f, amplitude=w.amplitude * a,
                               offset_uv=w.offset_uv * (a if w.shape == DC else 1.0), phase_deg=phase)


def _render_waveform(k, s, ctx, out, chans):
    a, b = ctx.span(s.settings)
    if not _varies(s.settings):
        _check_waveform(k, s, ctx.fs)
        _periodic(out, chans, a, b, lambda i0, m: _waveform(s.settings, ctx.fs, i0, m))
        return
    for c in chans:
        w = _channel_waveform(s.settings, ctx, s, c)
        try:
            _check_waveform(k, dataclasses.replace(s, settings=w), ctx.fs)
        except ValueError as e:
            raise ValueError(f"{e} (On channel {c}, with its ±{s.settings.freq_spread_pct:g} % frequency "
                             "difference.)") from e
        _periodic(out, [c], a, b, lambda i0, m, w=w: _waveform(w, ctx.fs, i0, m))


def _add_scaled(out: _Out, chans, start: int, values: np.ndarray, fac: dict | None):
    """out.add, each channel times its factor (None = all 1)."""
    if fac is None:
        out.add(chans, start, values)
    else:
        for c in chans:
            out.add([c], start, values * fac[c])


def _render_line(k, s, ctx, out, chans):
    w = s.settings
    nyq = ctx.fs / 2
    if w.freq_hz >= nyq:
        _fail(k, s, f"line frequency {w.freq_hz:g} Hz must be below Nyquist ({nyq:g} Hz).")
    ks = [h for h in range(1, int(w.harmonics) + 1) if w.freq_hz * h < nyq]
    if len(ks) < int(w.harmonics):
        warn(f"{BLOCK_NAME}: {int(w.harmonics) - len(ks)} line harmonic(s) at or above Nyquist ({nyq:g} Hz) skipped.")

    def hum(i0, m):
        tau = (i0 + np.arange(m)) / ctx.fs
        return sum(w.amplitude_uv / (h if w.falloff else 1) * np.sin(2 * np.pi * w.freq_hz * h * tau) for h in ks)
    a, b = ctx.span(w)
    fac = ctx.factors(s, chans, w.amp_spread_pct) if w.amp_spread_pct > 0 else None
    s0, e0 = max(a, out.lo), min(b, out.hi)
    for c0 in range(s0, e0, CHUNK):
        m = min(CHUNK, e0 - c0)
        _add_scaled(out, chans, c0, hum(c0 - a, m), fac)


def _noise(rng: np.random.Generator, color: str, m: int) -> np.ndarray:
    if color == WHITE or m <= 2:
        return rng.standard_normal(m)
    spec = np.fft.rfft(rng.standard_normal(m))
    f = np.arange(len(spec), dtype=np.float64)
    f[0] = np.inf                                  # no DC
    x = np.fft.irfft(spec / (np.sqrt(f) if color == PINK else f), m)
    return x / (x.std() or 1.0)


def _render_noise(k, s, ctx, out, chans):
    w = s.settings
    a, b = ctx.span(w)
    m = min(b, out.hi) - a                          # random draws up to the last sample needed
    if m <= 0 or min(b, out.hi) <= out.lo:
        return
    fac = ctx.factors(s, chans, w.amp_spread_pct) if w.amp_spread_pct > 0 else None
    if w.common:
        _add_scaled(out, chans, a, _noise(ctx.rng(s, 0), w.color, m) * w.rms_uv, fac)
    else:
        for c in chans:
            out.add([c], a, _noise(ctx.rng(s, 1, c), w.color, m) * (w.rms_uv * (fac[c] if fac else 1.0)))


def _spike_shape(fs: float, width: float) -> tuple[int, np.ndarray]:
    """(samples before the trough, waveform) of a unit-amplitude extracellular spike."""
    tau = np.arange(int(np.floor(-0.6e-3 * width * fs)), int(np.ceil(1.6e-3 * width * fs)) + 1) / fs
    w = width * 1e-3
    shape = -np.exp(-0.5 * (tau / (0.12 * w)) ** 2) + 0.35 * np.exp(-0.5 * ((tau - 0.45 * w) / (0.3 * w)) ** 2)
    return int(np.sum(tau < 0)), shape / -shape.min()   # trough exactly -1


def _spike_times(rng: np.random.Generator, rate: float, t0: float, t1: float, refractory: float) -> np.ndarray:
    t = np.sort(rng.uniform(t0, t1, rng.poisson(rate * max(t1 - t0, 0.0))))
    return t[np.diff(t, prepend=-np.inf) >= refractory] if refractory > 0 else t


def _render_spikes(k, s, ctx, out, chans):
    w = s.settings
    a, b = ctx.span(w)
    t0, t1 = a / ctx.fs, b / ctx.fs
    stim = ctx.stim[(ctx.stim >= t0) & (ctx.stim < t1)] if w.burst_after_events else np.zeros(0)
    for c in chans:
        for u in range(int(w.units)):
            pre, shape = _spike_shape(ctx.fs, UNIT_WIDTH[u])
            times = _spike_times(ctx.rng(s, 1, c, u), w.rate_hz, t0, t1, w.refractory_ms * 1e-3)
            if u == 0 and len(stim):
                jitter = ctx.rng(s, 2, c).uniform(-1e-3, 1e-3, (len(stim), len(BURST_S)))
                times = np.sort(np.concatenate([times, (stim[:, None] + np.array(BURST_S)[None, :] + jitter).ravel()]))
            starts = np.round(times * ctx.fs).astype(np.int64) - pre
            starts = starts[(starts >= 0) & (starts + len(shape) <= ctx.n)]   # whole spikes only
            ctx.counts["spikes"] = ctx.counts.get("spikes", 0) + len(starts)
            out.add_at([c], starts, w.amplitude_uv * UNIT_SIZE[u] * shape)


def _event_times(s: Signal, ctx: _Ctx) -> tuple[np.ndarray, list[str], np.ndarray]:
    """(times, labels, times with a response) of an Events signal."""
    w = s.settings
    end = min(w.stop_s, ctx.n / ctx.fs) if w.stop_s > 0 else ctx.n / ctx.fs
    t = np.arange(w.first_s, end, w.interval_s) if w.interval_s > 0 else np.zeros(0)
    if w.jitter_ms > 0 and len(t):
        t = t + ctx.rng(s, 0).uniform(-w.jitter_ms * 1e-3, w.jitter_ms * 1e-3, len(t))
    keep = (t >= 0) & (t < ctx.n / ctx.fs)
    first = (np.arange(len(t)) % 2 == 0) | (not w.alternate)
    t, first = t[keep], first[keep]
    name = str(w.label).replace(",", " ").strip() or "event"
    name2 = str(w.label2).replace(",", " ").strip() or "event 2"
    labels = [name if f else name2 for f in first]
    return t, labels, t[first]


def _evoked(fs: float, amp: float) -> np.ndarray:
    tau = np.arange(int(0.3 * fs)) / fs
    return amp * (-np.exp(-0.5 * ((tau - 0.03) / 0.01) ** 2) + 0.6 * np.exp(-0.5 * ((tau - 0.08) / 0.025) ** 2))


def _stim_pulse(fs: float, amp: float) -> np.ndarray:
    k = max(1, int(round(0.2e-3 * fs)))                 # 0.2 ms per phase
    tail = 0.2 * amp * np.exp(-np.arange(max(1, int(round(5e-3 * fs)))) / max(1.0, 1e-3 * fs))
    return np.concatenate([np.full(k, amp), np.full(k, -amp), tail])


def _render_events(k, s, ctx, out, chans):
    w = s.settings
    if w.evoked_uv <= 0 and w.artifact_uv <= 0:
        return
    kernel = np.zeros(int(0.3 * ctx.fs) if w.evoked_uv > 0 else 0)
    if w.evoked_uv > 0:
        kernel += _evoked(ctx.fs, w.evoked_uv)
    if w.artifact_uv > 0:
        pulse = _stim_pulse(ctx.fs, w.artifact_uv)
        kernel = np.pad(kernel, (0, max(0, len(pulse) - len(kernel))))
        kernel[:len(pulse)] += pulse
    _, _, resp = _event_times(s, ctx)
    starts = np.round(resp * ctx.fs).astype(np.int64)
    if w.amp_spread_pct > 0:
        for c, f in ctx.factors(s, chans, w.amp_spread_pct).items():
            out.add_at([c], starts, kernel * f)
    else:
        out.add_at(chans, starts, kernel)


def _render_artifacts(k, s, ctx, out, chans):
    w = s.settings
    length = max(1, int(round(w.length_ms * 1e-3 * ctx.fs)))
    decay = np.exp(-np.arange(length) / max(1.0, length / 4))
    fac = ctx.factors(s, chans, w.amp_spread_pct) if w.amp_spread_pct > 0 else None

    def place(rng, targets):
        for start in rng.uniform(0, max(0, ctx.n - length), int(w.count)).astype(np.int64):
            if w.shape == POP:
                wave = w.amplitude_uv * rng.choice([-1.0, 1.0]) * decay
            else:
                wave = w.amplitude_uv * rng.standard_normal(length)
            _add_scaled(out, targets, int(start), wave, fac)
    if w.common:
        place(ctx.rng(s, 0), chans)
    else:
        for c in chans:
            place(ctx.rng(s, 1, c), [c])


RENDER = {WAVEFORM: _render_waveform, NOISE: _render_noise, LINE: _render_line, SPIKES: _render_spikes,
          EVENTS: _render_events, ARTIFACTS: _render_artifacts, **kinds.RENDER}


def _size(p: SignalGeneratorParams) -> tuple[float, int, int]:
    fs, n_ch = float(p.fs), int(p.n_channels)
    n = int(round(p.duration * fs))
    if n < 2:
        raise ValueError(f"{BLOCK_NAME}: {p.duration:g} s at {fs:g} Hz is shorter than 2 samples.")
    if n * n_ch > MAX_SAMPLES:
        raise ValueError(f"{BLOCK_NAME}: {n_ch} channels × {n} samples is too large; "
                         "use fewer channels, a shorter duration or a lower sampling rate.")
    return fs, n_ch, n


def render(p: SignalGeneratorParams, signals: list[Signal], channels: list[int], lo: int = 0, hi: int | None = None,
           only: int | None = None) -> tuple[np.ndarray, tuple[np.ndarray, list[str]], dict]:
    """Samples [lo, hi) of these channels: (data, (event times, labels), counts). `only` = render just the
    signal with this id (the window's preview); events of every signal still count for the responses."""
    fs, n_ch, n = _size(p)
    hi = n if hi is None else min(hi, n)
    ctx = _Ctx(fs, n, int(p.seed), np.zeros(0), {}, n_ch, str(p.probe), float(p.pitch_um), signals=list(signals))
    amp_view = only is not None and any(s.id == only and s.kind == AMPLIFIER for s in signals)
    ev_t, ev_l, stim = [], [], []
    for s in signals:
        if s.kind == EVENTS and s.on:
            t, labels, resp = _event_times(s, ctx)
            ev_t.append(t)
            ev_l += labels
            stim.append(resp)
    times = np.concatenate(ev_t) if ev_t else np.zeros(0)
    order = np.argsort(times, kind="stable")
    ctx.stim = np.sort(np.concatenate(stim)) if stim else np.zeros(0)
    out = _Out(channels, lo, hi)
    last = []                                       # Electrodes, Amplifier: after everything they change
    for k, s in enumerate(signals, start=1):
        if amp_view:                                # an amplifier's preview: what it does to the rest
            if not s.on and s.id != only:
                continue
        elif (s.id != only) if only is not None else not s.on:
            continue
        chans = [c for c in (range(1, n_ch + 1) if s.channels is None else s.channels) if c in out.row]
        if s.channels is not None and only is None:
            missing = [c for c in s.channels if not 1 <= c <= n_ch]
            if missing:
                warn(f"{BLOCK_NAME}: signal {k} ({title(s)}): channel(s) {ids_text(missing)} do not exist "
                     f"({n_ch} channels) and are left out.")
            if not s.channels:
                warn(f"{BLOCK_NAME}: signal {k} ({title(s)}) has no channel ticked.")
        if chans and s.kind in kinds.LAST:
            last.append((k, s, chans))
        elif chans:
            RENDER[s.kind](k, s, ctx, out, chans)
    for k, s, chans in sorted(last, key=lambda item: kinds.LAST.index(item[1].kind)):
        if s.kind == ELECTRODES:
            kinds.render_electrodes(k, s, ctx, out, chans, apply_gain=only is None or amp_view)
        else:
            kinds.render_amplifier(k, s, ctx, out, chans)
    ctx.counts["events"] = len(times)
    info = {key: v for key, v in ctx.info.items() if not key.startswith("_")}
    if info.get("neurons") is not None or any(s.on and s.kind in SPATIAL for s in signals):
        pos, _ = ctx.positions()
        info["probe"] = {"layout": ctx.probe, "positions_um": [[None if np.isnan(v) else round(float(v), 2)
                                                                 for v in xy] for xy in pos]}
    ctx.counts.update(info)
    return out.data, (times[order], [ev_l[i] for i in order]), ctx.counts


@processor(BLOCK_NAME, inputs={}, outputs={"out": SignalData}, params=SignalGeneratorParams,
           window=BLOCK_NAME, describe=describe)
def signal_generator(p: SignalGeneratorParams, **inputs) -> SignalData:
    """A synthetic recording: add waveforms (like a function generator), noise, line noise, spikes, events
    and artifacts to the channels you choose (no input). Double-click the block to add signals."""
    fs, n_ch, _ = _size(p)
    signals = parse_signals(p.signals, strict=True)
    channels = list(range(1, n_ch + 1))
    data, (ev_t, ev_l), counts = render(p, signals, channels)
    step = {"op": BLOCK_NAME, **to_dict(p)}
    header = {"generated": {"signals": sum(s.on for s in signals), **counts}}
    return SignalData(data=data, fs=fs, t0=0.0, channels=channels, event_times=ev_t, event_labels=ev_l,
                      header=header, history=[step], source={"format": "generated", "name": BLOCK_NAME, "path": ""})


def preview_span(p: SignalGeneratorParams, s: Signal) -> tuple[float, float]:
    """A time range that shows one signal well (a few cycles, one sweep, two bursts, …)."""
    w = s.settings
    start = getattr(w, "start_s", 0.0)
    if s.kind == WAVEFORM:
        f = w.sweep_from_hz if w.mode == SWEEP else w.freq_hz
        length = 3 / f if f > 0 else 1.0
        if w.shape == DC:
            length = 1.0
        elif w.mode == SWEEP:
            length = w.sweep_s
        elif w.mode == BURST:
            length = 2 * w.burst_interval_s
        elif w.mode in (AM, FM, PM) and w.mod_hz > 0:
            length = max(length, 2 / w.mod_hz)
    elif s.kind == LINE:
        length = 3 / w.freq_hz
    elif s.kind == EVENTS:
        start, length = max(0.0, w.first_s - 0.2 * w.interval_s), 2.5 * w.interval_s
    elif s.kind == ARTIFACTS:
        start, length = 0.0, p.duration
    elif s.kind in REALISTIC:
        start, length = kinds.preview_span(s.kind, w, p.duration)
    else:
        length = 1.0
    end = min(p.duration, start + length)
    return min(start, end), end


def preview(p: SignalGeneratorParams, signals: list[Signal], sid: int, channel: int,
            max_samples: int = 2_000_000) -> tuple[np.ndarray, np.ndarray]:
    """(times, values) of one signal alone on one channel over its preview_span (raises ValueError like
    the block)."""
    s = next(s for s in signals if s.id == sid)
    t0, t1 = preview_span(p, s)
    lo = int(np.floor(t0 * p.fs))
    hi = max(lo + 2, min(int(np.ceil(t1 * p.fs)), lo + max_samples))
    data, _, _ = render(p, signals, [channel], lo, hi, only=sid)
    return (lo + np.arange(data.shape[1])) / p.fs, data[0]
