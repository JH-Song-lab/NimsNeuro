"""Rules every block keeps, checked on every registered block (built in, or a module added later).

The framework relies on these: the cache and Live preview need the same result for the same input and an
untouched input; RAM / Save blocks need results that save and load back unchanged; the palette, block help
and workspace files need a description and parameters that survive saving. A new block is checked here
without writing a test; its own test file (modules/) only needs to check what it computes.

Each block runs with its default settings on sample data (tests/helpers/samples.py), once with its optional
inputs connected and once without. Stopping with a ValueError is allowed (the message is what the user sees,
e.g. "choose the group column"); any other exception is a bug.
"""
from __future__ import annotations

import os
import tempfile
from functools import lru_cache

from helpers.changed import pick
from helpers.compare import check, same, snapshot
from helpers.samples import inputs_for
from nims.framework.core.params import from_dict, to_dict
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.warnings import collect
from nims.framework.datatype import DataObject, TableData


def blocks() -> list[str]:
    """Every user-visible block (categories starting with "_" are test-only); on a --changed run the changed ones."""
    return pick(sorted(n for n, s in PROCESSORS.items() if not s.category.startswith("_")))


# --- running every block once (shared by the tests below) -------------------------------------------------
class Run:
    def __init__(self, spec, optional: bool):
        self.spec, self.optional = spec, optional
        self.params = spec.params_cls()
        self.inputs = inputs_for(spec, optional=optional)
        self.before = {k: snapshot(v) for k, v in self.inputs.items()}
        self.outputs, self.error, self.crash = None, None, None
        try:
            with collect():
                self.outputs = spec.run(self.params, self.inputs)
        except ValueError as e:
            self.error = str(e)
        except Exception as e:
            self.crash = f"{type(e).__name__}: {e}"

    def label(self) -> str:
        return f"{self.spec.name} ({'optional inputs connected' if self.optional else 'optional inputs empty'})"


@lru_cache(maxsize=None)
def runs() -> list[Run]:
    out = []
    for name in blocks():
        spec = PROCESSORS[name]
        out.append(Run(spec, optional=True))
        if spec.optional_inputs():
            out.append(Run(spec, optional=False))
    return out


def results():
    for r in runs():
        if r.outputs is not None:
            for port, value in r.outputs.items():
                yield r, port, value


# --- declaration ---------------------------------------------------------------------------------------------
def test_every_block_has_a_description():
    check([f"{n}: no docstring (it is the block's help text)" for n in blocks() if not PROCESSORS[n].doc.strip()])


def test_every_block_declares_data_ports():
    problems = []
    for n in blocks():
        spec = PROCESSORS[n]
        for port, t in {**spec.inputs, **spec.outputs_for(spec.params_cls())}.items():
            if not (isinstance(t, type) and issubclass(t, DataObject)):
                problems.append(f"{n}: port '{port}' has type {t!r}, not a data type from nims.framework.datatype")
        if spec.kind == "view" and "in" not in spec.fixed_inputs():
            problems.append(f"{n}: a view block needs an input 'in'")
    check(problems)


def test_default_parameters_survive_a_workspace_save():
    problems = []
    for n in blocks():
        spec = PROCESSORS[n]
        try:
            p = spec.params_cls()
            if from_dict(spec.params_cls, to_dict(p)) != p:
                problems.append(f"{n}: parameters change when saved and loaded")
        except Exception as e:
            problems.append(f"{n}: {type(e).__name__}: {e}")
    check(problems)


# --- running -------------------------------------------------------------------------------------------------
def test_every_block_runs_on_sample_data_or_says_what_to_do():
    problems = [f"{r.label()}: crashed with {r.crash}" for r in runs() if r.crash]
    problems += [f"{r.label()}: error message too short to help the user: {r.error!r}"
                 for r in runs() if r.error is not None and len(r.error.strip()) < 15]
    check(problems)


def test_every_block_returns_its_declared_outputs():
    problems = []
    for r in runs():
        if r.outputs is None:
            continue
        declared = r.spec.outputs_for(r.params)
        missing = set(declared) - set(r.outputs)
        if missing:
            problems.append(f"{r.label()}: did not return {sorted(missing)}")
        for port, value in r.outputs.items():
            if port in declared and not isinstance(value, declared[port]):
                problems.append(f"{r.label()}: '{port}' is {type(value).__name__}, declared "
                                f"{declared[port].__name__}")
    check(problems)


def test_inputs_are_not_changed():
    """Inputs are shared with other blocks and the cache: a block copies before it changes anything."""
    problems = []
    for r in runs():
        for port, value in r.inputs.items():
            if not same(r.before[port], snapshot(value)):
                problems.append(f"{r.label()}: changed its input '{port}' in place")
    check(problems)


def test_same_input_gives_the_same_result():
    """The cache and Live preview reuse results by parameters + input: no hidden state, seeded randomness."""
    problems = []
    for r in runs():
        if r.outputs is None or not r.optional:
            continue
        again = r.spec.run(r.params, inputs_for(r.spec, optional=True))
        for port, value in r.outputs.items():
            if isinstance(value, DataObject) and not same(snapshot(value), snapshot(again.get(port))):
                problems.append(f"{r.label()}: '{port}' differs between two runs on the same input")
    check(problems)


def test_results_record_the_step_in_their_history():
    """history goes into saved files (NWB, …): a new result ends with a step of its own,
    {"op": <block>, <settings>…} (x.derive(data, step) does it). Passing an input on unchanged is fine."""
    problems = []
    for r, port, value in results():
        if r.spec.kind == "view" or not hasattr(value, "history"):
            continue
        given = [x for v in r.inputs.values() for x in (v if isinstance(v, list) else [v]) if x is not None]
        if any(value is x for x in given):
            continue
        last = value.history[-1] if value.history else None
        inherited = any(getattr(x, "history", None) and x.history[-1] == last for x in given)
        if not (isinstance(last, dict) and last.get("op")) or inherited:
            problems.append(f"{r.label()}: '{port}' history ends with {last!r}, expected a step of its own "
                            f"{{'op': '{r.spec.name}', …}}")
    check(problems)


def test_results_save_and_load_back_unchanged():
    """RAM / Save blocks keep results as files; what comes back must be what was saved."""
    problems = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, (r, port, value) in enumerate(results()):
            if r.spec.kind == "view" or not isinstance(value, DataObject):
                continue
            path = os.path.join(tmp, f"{i}.npz")
            try:
                value.save(path)
                back = DataObject.load(path)
            except Exception as e:
                problems.append(f"{r.label()}: '{port}' cannot be saved: {type(e).__name__}: {e}")
                continue
            if type(back) is not type(value) or not same(snapshot(value), snapshot(back)):
                problems.append(f"{r.label()}: '{port}' comes back different after save / load")
    check(problems)


def test_result_tables_say_what_a_row_is():
    """A table's column roles name columns it has, and its id columns together are different on every row
    (statistics rely on that to know what one row, i.e. one sample, is)."""
    problems = []
    for r, port, value in results():
        if r.spec.kind == "view" or not isinstance(value, TableData):
            continue
        missing = [c for c in value.roles if c not in value.df.columns]
        if missing:
            problems.append(f"{r.label()}: '{port}' gives roles to columns it does not have: {missing}")
        if value.ids and value.df.duplicated(subset=value.ids).any():
            problems.append(f"{r.label()}: '{port}' has several rows with the same {' × '.join(value.ids)} "
                            f"(id columns must tell the rows apart)")
    check(problems)


def test_view_blocks_pass_their_input_through():
    problems = []
    for r in runs():
        if r.spec.kind != "view" or r.outputs is None:
            continue
        for port, value in r.outputs.items():
            if value is not r.inputs.get("in"):
                problems.append(f"{r.label()}: output '{port}' is not the input (view blocks only show data)")
    check(problems)
