"""Every block taking a continuous signal says how much memory it needs, and the number holds: run on a signal in
memory and on one still in its file (with a few settings that change the work), the most it allocates (numpy
arrays included, tracemalloc) is never more than the need the engine checks before running it (else a Run the
check lets through could run out of memory), and the need is not more than about twice that (else it stops runs
that would fit).

    python tests/run_tests.py contract/test_block_memory          # prints every block's need / peak
"""
import os
import tracemalloc

import numpy as np

from helpers.changed import pick
from helpers.in_file import in_file
from helpers.samples import inputs_for
from nims.framework.core import load_plugins
from nims.framework.core.params import from_dict
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.warnings import collect
from nims.framework.datatype import SignalData
from nims.framework.datatype.annotations import annotate
from nims.framework.datatype.lazy import LazyArray, materialize
from nims.framework.graph.engine import Engine

load_plugins()
PARTS = 8                    # the runner splits the blocks over this many processes (NIMS_TEST_PART="k/n")
FS = 1000.0
SHAPES = [(4, 50_000), (8, 25_000), (1, 200_000)]   # 0.8 MB each: channels vs samples (one channel: the
                                                     # per-sample work of one channel at a time shows)
SLACK = 1024 ** 2                            # fixed costs (tables, filter designs) below this are not judged
SMALL = 256 * 1024                           # allocations this small never decide whether a step fits
TOO_MUCH = 2.0
# reads as many channels at once as the free memory allows: its need is the least it can work with
ADAPTS_IN_FILE = {"Spike Detection"}
# the need depends on the data (threshold crossings, saturated stretches): it covers the worst case, so it may be
# far above what a quiet test signal uses (only "never less" is checked)
WORST_CASE = {"Spike Detection", "Saturation blanking"}

# settings every run of a block starts from (fewer iterations: the memory does not depend on them)
BASE = {"Extended Infomax ICA": {"max_iter": 30}, "FastICA artifact removal": {"max_iter": 30}}
# a block that is not lazy gets the file read by the engine (the same for all): checked on one of them
FILE_CHECKED_FOR = "Envelope"   # (keeps nothing between runs: Smooth keeps a Gaussian's response)
# settings that change the work (each is also run with the defaults)
VARIANTS = {
    "Smooth": [{"method": "Gaussian", "sigma_ms": 20.0}, {"method": "Savitzky-Golay", "window_ms": 21.0},
               {"method": "Gaussian", "sigma_ms": 5000.0}],
    "Envelope": [{"method": "Rectify |x|"}, {"method": "Rectify + low-pass"}],
    "Line noise removal": [{"method": "Notch filter bank (zero phase)"}, {"method": "Notch filter bank (causal)"}],
    "Spectral analysis": [{"spec_method": "Morlet wavelet"}, {"spec_method": "Multitaper"}, {"average": True},
                          {"spec_method": "Multitaper", "mt_nw": 8.0}],
    "Hilbert (amplitude & phase)": [{"low": 4.0, "high": 8.0}],
    "Resample": [{"target_fs": 500.0}, {"target_fs": 2000.0}],
    "Granger causality": [{"order_mode": "Fixed", "order": 10}, {"max_order": 50}],
    "Cross-correlation": [{"max_lag_ms": 500.0}, {"downsample_hz": 200.0}],
    "Coherence": [{"segment": 4.0}],
    "Phase-amplitude coupling": [{"surrogates": 10}, {"comodulogram": True, "como_phase_to": 8.0,
                                                       "como_amp_to": 90.0}],
    "Expression": [{"formula": "abs(x) * 2 + x ** 2"}, {"formula": "(x + 1) * ((x + 2) * ((x + 3) * (x + 4)))"}],
    "Measure": [{"start": 0.0, "end": 25.0, "m_peak": True, "m_latency": True, "m_mean": True, "m_area": True,
                 "m_rms": True}],
    "Entropy & complexity": [{"window_s": 5.0, "step_s": 5.0}],
    "Oscillation events": [{"combine": "Mean of the chosen channels"}],
    "Saturation blanking": [{"blank": "Every channel"}],
    "Downsample": [{"mode": "Target rate", "target_fs": 250.0}, {"method": "Decimate (IIR, zero phase)"}],
    "Artifact rejection": [{"auto": True}],
    "Events": [{"source": "Threshold", "channel": "1"}],
    "Epochs": [{"length": 1.0}, {"before": 0.5, "after": 1.5, "baseline": "mean before onset"}],
    "Frequency filter": [{"design": "FIR (window method)"}],
}
SPIKE_BLOCKS = {"Spike-triggered average", "Template realign", "Spike Curation", "Spike Detection"}


def signal(n_ch, n, bad=False):
    rng = np.random.default_rng(1)
    t = np.arange(n) / FS
    d = rng.normal(0, 20, size=(n_ch, n)) + 30 * np.sin(2 * np.pi * 10 * t)[None]
    x = SignalData(data=d.astype(np.float32), fs=FS, channels=list(range(1, n_ch + 1)))
    return annotate(x, channels=[2]) if bad else x


def blocks():
    """The blocks to check: all, or the changed ones on a --changed run; of those the part this process does."""
    part, parts = map(int, os.environ.get("NIMS_TEST_PART", "0/1").split("/"))
    names = set(pick(sorted(n for n, _ in signal_blocks()))[part::parts])
    return [(n, s) for n, s in signal_blocks() if n in names]


def signal_blocks():
    only = [s.strip() for s in os.environ.get("NIMS_MEMORY_ONLY", "").split(",") if s.strip()]
    for name, spec in sorted(PROCESSORS.items()):
        if spec.category.startswith("_") or not any(t is SignalData for t in spec.inputs.values()) \
                or (only and name not in only):
            continue
        yield name, spec


def _inputs(name, spec, n_ch, n):
    ins = inputs_for(spec)
    if name == "Measure":
        ins["epochs"] = None
    if name == "Resample":
        ins["match"] = None           # else it takes the rate of the signal connected there
    if name in SPIKE_BLOCKS:   # the spikes must be the signal's own: the sample recording as it is
        return ins
    for port, v in list(ins.items()):
        if isinstance(v, SignalData):
            ins[port] = signal(n_ch, n, bad=name == "Bad channel interpolation")
        elif isinstance(v, list):
            ins[port] = [signal(n_ch, n) for _ in v]
    return ins


def _signals(ins):
    for v in ins.values():
        for x in (v if isinstance(v, list) else [v]):
            if isinstance(x, SignalData):
                yield x


def _peak(spec, params, ins) -> int:
    tracemalloc.start()
    base = tracemalloc.get_traced_memory()[0]
    try:
        with collect():
            run = ins if spec.lazy else materialize(ins)   # what the engine does for a block taking arrays
            spec.run(params, run)
        return tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()


def _first_in_file(ins, y):
    out = dict(ins)
    for port, v in out.items():
        if isinstance(v, SignalData):
            out[port] = y
            break
    return out


def test_every_signal_block_needs_at_least_what_it_uses_and_not_much_more():
    report, wrong = [], []
    for name, spec in blocks():
        for params in [{}] + VARIANTS.get(name, []):
            p = from_dict(spec.params_cls, dict(BASE.get(name, {}), **params))
            try:                                  # once small first: what it imports is not counted
                with collect():
                    small = _inputs(name, spec, 2, 3000)
                    spec.run(p, small if spec.lazy else materialize(small))
            except Exception:
                pass
            for n_ch, n in SHAPES[:1] if name in SPIKE_BLOCKS else SHAPES:
                ins = _inputs(name, spec, n_ch, n)
                if name == "Epochs" and "length" in params:   # fixed windows: no events connected
                    ins["events"] = None
                size = sum(int(x.data.nbytes) for x in _signals(ins))
                first = next(_signals(ins))
                with in_file(first, piece_bytes=1 << 20) as y:
                    modes = [("memory", ins)]
                    if spec.lazy or name == FILE_CHECKED_FOR:
                        modes.append(("file", _first_in_file(ins, y)))
                    for where, value in modes:
                        need = Engine._need(spec, p, value)
                        try:
                            peak = _peak(spec, p, value)
                        except ValueError as e:   # settings the sample cannot take
                            report.append(f"{name} {params} {where}: skipped ({e})")
                            continue
                        line = (f"{name} {params} {n_ch}x{n} {where}: need {need / size:.2f} × input, "
                                f"peak {peak / size:.2f}")
                        report.append(line)
                        if need + SMALL < peak and not (where == "file" and name in ADAPTS_IN_FILE):
                            wrong.append("needs more than it says: " + line)
                        elif need > TOO_MUCH * peak + SLACK + 0.25 * size and name not in WORST_CASE:
                            wrong.append("says far more than it needs: " + line)
    if os.environ.get("NIMS_MEMORY_REPORT"):
        print("\n".join(report))
    assert not wrong, "\n".join(wrong)


def test_a_need_never_stops_a_run_by_itself():
    """The engine asks every block's need before running it: inputs it cannot size (not connected, another data type,
    a rate of 0) give the default estimate instead of an error, so the block's own message says what is wrong."""
    from nims.framework.datatype import EventData
    odd = [None, EventData(np.array([0.5]), labels=["a"]),
           SignalData(data=np.zeros((2, 10), np.float32), fs=0.0, channels=[1, 2])]
    for name, spec in PROCESSORS.items():
        p = spec.params_cls()
        for value in odd:
            ins = {port: value for port in spec.fixed_inputs()}
            for base in spec.variadic():
                ins[base] = [value]
            for base in spec.grouped():
                ins[base] = {1: {f"{base}1.1": value}, 2: {f"{base}2.1": value}}
            assert Engine._need(spec, p, ins) >= 0, name


def test_the_run_check_does_not_take_events_it_cannot_count_for_none():
    """Before a Run no event exists yet: Epochs after an Events block is sized as two epochs per window length over
    the signal, not as nothing (it used to give 0 bytes, and so did every block below it)."""
    from nims.framework.graph import model as M
    from nims.framework.graph.run_check import Est, block_estimate
    node = M.ProcessorNode("Epochs", {"before": 0.5, "after": 0.5})
    need, out = block_estimate(node, [("in", Est(8 * 200_000 * 4, False, 8, 1000.0)), ("events", Est(0))])
    assert out.bytes == 2 * 200 * 8 * 1000 * 4 and need >= out.bytes
