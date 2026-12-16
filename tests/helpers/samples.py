"""Sample data of every data type, made from one small recording so the pieces fit together.

    sample(SignalData)            a 4-channel, 2 s recording at 20 kHz with spikes and events
    sample(SpikeData, seed=1)     another variant (different noise, spike times and amplitudes)

The signal has a shared 10 Hz rhythm on channels 1–2, negative spikes of two sizes on every channel and
events "A" / "B" every 0.25 s. Spikes, clusters, epochs, spectra and time-frequency data are made from it
by the real blocks with their default settings, so spikes sit on the signal they came from and epochs on
its events. Every call returns a fresh copy: tests may change what they get.
"""
from __future__ import annotations

import copy
from functools import lru_cache

import numpy as np
import pandas as pd

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.datatype import (DATA_TYPES, ClusterData, DataObject, EpochedData, EpochTfrData, EventData, SignalData,
                       SpectrogramData, SpectrumData, SpikeData, TableData)

load_plugins()

FS = 20000.0
SECONDS = 2.0
CHANNELS = [1, 2, 3, 4]
EVENT_TIMES = np.arange(0.25, SECONDS - 0.2, 0.25)
SPIKE_SHAPE = -np.exp(-0.5 * ((np.arange(40) - 10) / 3.0) ** 2) + 0.35 * np.exp(-0.5 * ((np.arange(40) - 22) / 6.0) ** 2)


def _run(block: str, **inputs) -> dict:
    spec = PROCESSORS[block]
    return spec.run(spec.params_cls(), inputs)


@lru_cache(maxsize=None)
def _signal(seed: int) -> SignalData:
    rng = np.random.default_rng(seed)
    n = int(FS * SECONDS)
    t = np.arange(n) / FS
    data = rng.normal(0, 5, size=(len(CHANNELS), n))
    data[:2] += 20 * np.sin(2 * np.pi * 10 * t)
    spike_times = {}
    for row in range(len(CHANNELS)):
        starts = np.sort(rng.choice(np.arange(100, n - 100, 60), size=40, replace=False))
        amps = np.where(np.arange(starts.size) % 2 == 0, 90.0, 50.0) * (1 + 0.1 * seed)
        for s, a in zip(starts, amps):
            data[row, s:s + SPIKE_SHAPE.size] += a * SPIKE_SHAPE
        spike_times[CHANNELS[row]] = (starts + 10) / FS
    labels = ["A" if i % 2 == 0 else "B" for i in range(EVENT_TIMES.size)]
    x = SignalData(data=data.astype(np.float32), fs=FS, channels=list(CHANNELS),
                   events=EventData(EVENT_TIMES.copy(), labels=labels),
                   source={"format": "test", "name": f"sample{seed}"}, history=[{"op": "sample"}])
    x.header["spike_times"] = spike_times
    return x


@lru_cache(maxsize=None)
def _make(kind: str, seed: int) -> DataObject:
    if kind == "signal":
        return _signal(seed)
    if kind == "events":
        x = _signal(seed)
        return EventData(times=x.events.times.copy(), labels=list(x.events.labels), durations=np.zeros(x.events.times.size),
                         source=dict(x.source), history=[{"op": "sample"}])
    if kind == "table":
        rng = np.random.default_rng(seed)
        n = 16
        return TableData(df=pd.DataFrame({"channel": CHANNELS * 4, "group": ["A"] * 8 + ["B"] * 8,
                                          "value": rng.normal(size=n) + np.repeat([0.0, 1.0], 8),
                                          "other": rng.normal(size=n), "p": rng.uniform(0, 0.2, n)}),
                         history=[{"op": "sample"}])
    if kind == "spikes":
        return _run("Spike Detection", **{"in": _signal(seed), "sorting": None})["spikes"]
    if kind == "clusters":
        return _run("Spike Clustering", spikes=_make("spikes", seed))["clusters"]
    if kind == "epochs":
        return _run("Epochs", **{"in": _signal(seed), "events": _make("events", seed)})["out"]
    if kind in ("spectrum", "spectrogram"):
        out = _run("Spectral analysis", **{"in": _signal(seed)})
        return out["psd" if kind == "spectrum" else "spectrogram"]
    if kind == "tfr":
        return _run("Epoch time-frequency", **{"in": _make("epochs", seed)})["out"]
    raise KeyError(kind)


# most specific first: a ClusterData is also a SpikeData
KINDS = [(ClusterData, "clusters"), (SpikeData, "spikes"), (EpochTfrData, "tfr"), (SpectrogramData, "spectrogram"),
         (SpectrumData, "spectrum"), (EpochedData, "epochs"), (SignalData, "signal"), (EventData, "events"),
         (TableData, "table")]


def _own_example(t: type) -> bool:
    """A data type may give its own sample: a classmethod example(seed) on the class itself."""
    return isinstance(t, type) and "example" in vars(t)


def sample_types() -> dict[str, type]:
    """Every sample kind -> its data type (the ones above, plus types that give their own example)."""
    out = {kind: cls for cls, kind in KINDS}
    out.update({cls.kind: cls for cls in DATA_TYPES.values() if _own_example(cls) and cls.kind not in out})
    return out


def kind_of(t: type) -> str:
    """The sample kind for a port type (any data -> a signal)."""
    for cls, kind in KINDS:
        if issubclass(t, cls):
            return kind
    if t is DataObject:
        return "signal"
    if _own_example(t):
        return t.kind
    raise KeyError(f"no sample for {t.__name__}: give the class an example(seed) classmethod "
                   f"(or add it to tests/helpers/samples.py)")


def sample(t: type | str, seed: int = 0) -> DataObject:
    """A fresh sample of data type `t` (a class, or a kind name like "spikes")."""
    kind = t if isinstance(t, str) else kind_of(t)
    if kind not in {k for _, k in KINDS}:
        return copy.deepcopy(DATA_TYPES[kind].example(seed))
    return copy.deepcopy(_make(kind, seed))


def inputs_for(spec, seed: int = 0, optional: bool = True) -> dict:
    """Inputs for a block the way the engine passes them: every fixed port, optional ones connected
    (or None with optional=False), two of each variadic input, two groups of two of each grouped input."""
    opt = spec.optional_inputs()
    ins = {}
    for port, t in spec.fixed_inputs().items():
        ins[port] = None if (port in opt and not optional) else sample(t, seed)
    for base, t in spec.variadic().items():
        ins[base] = [sample(t, seed), sample(t, seed + 1)]
    for base, t in spec.grouped().items():
        ins[base] = {g: {f"{base}{g}.{n}": sample(t, seed + 2 * (g - 1) + n - 1) for n in (1, 2)} for g in (1, 2)}
    return ins
