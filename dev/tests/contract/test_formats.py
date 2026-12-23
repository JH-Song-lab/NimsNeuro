"""Rules every file format keeps, checked on every registered writer and the reader of its extension.

Each writer saves a sample of every data type it accepts; when a reader opens that extension, the file must
come back as the same kind of data with the same shape. Format-specific details (units, annotations, header
fields) are tested in io/.
"""
from __future__ import annotations

import os
import tempfile

import numpy as np

from helpers.compare import check
from helpers.samples import KINDS, sample
from nims.framework.core.registry import READERS, find_reader
from nims.framework.datatype import SignalData
from nims.framework.io.writer_registry import WRITERS

# (writer, data kind) whose file another kind of data comes back from, and why
KNOWN = {
    ("CSV", "table"): "the CSV reader opens every CSV as a signal (TODO: open result tables as tables)",
}


def written(tmp: str):
    """(writer name, kind, sample, path or exception) for every writer × accepted data type."""
    for name in sorted(WRITERS):
        w = WRITERS[name]
        for cls, kind in KINDS:
            if not w.accepts(cls):
                continue
            x = sample(kind)
            try:
                path = w.write(x, os.path.join(tmp, f"{kind}_{w.extension}.{w.extension}"))
            except Exception as e:
                path = e
            yield name, kind, x, path


def test_every_reader_says_what_it_opens():
    problems = [f"reader {n}: no extensions and not a folder reader" for n, r in READERS.items()
                if not r.extensions and not r.folder and r.matcher is None]
    check(problems)


def test_every_writer_writes_what_it_accepts_and_reads_back():
    problems = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, kind, x, path in written(tmp):
            label = f"{name} ← {kind}"
            if isinstance(path, Exception):
                problems.append(f"{label}: cannot write: {type(path).__name__}: {path}")
                continue
            reader = find_reader(path)
            if reader is None or (name, kind) in KNOWN:
                continue
            try:
                y = reader.func(path)
            except Exception as e:
                problems.append(f"{label}: {reader.name} cannot read it back: {type(e).__name__}: {e}")
                continue
            if type(y) is not type(x):
                problems.append(f"{label}: read back as {type(y).__name__}, not {type(x).__name__}")
            elif isinstance(x, SignalData):
                if y.data.shape != x.data.shape or not np.isclose(y.fs, x.fs):
                    problems.append(f"{label}: shape {y.data.shape} at {y.fs} Hz, saved {x.data.shape} at {x.fs} Hz")
                elif np.corrcoef(np.ravel(x.data), np.ravel(y.data))[0, 1] < 0.999:
                    problems.append(f"{label}: samples differ beyond the format's resolution")
    check(problems)
