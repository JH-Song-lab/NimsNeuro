"""A signal whose samples stay in a file (FileArray), made from one in memory, for testing blocks on large recordings.

    with in_file(x, piece_bytes=4096) as y:   # y.data is a FileArray over an .npy of x.data
        out = block(y)                        # read in pieces of about piece_bytes (several pieces, small test data)
"""
from __future__ import annotations

import dataclasses
import os
import tempfile
from contextlib import contextmanager

import numpy as np

from nims.framework.datatype import lazy
from nims.framework.datatype.lazy import FileArray, close_files, open_file


def _open_npy(path):
    return np.load(path, mmap_mode="r")


def read_npy(path, rows, start, stop):
    part = open_file(path, _open_npy)[:, start:stop]
    return np.array(part if rows is None else part[rows], np.float32)


@contextmanager
def in_file(x, piece_bytes: int = 4096, chunk: int | None = None):
    before = lazy.BLOCK_BYTES
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "x.npy")
        np.save(path, np.asarray(x.data, np.float32))
        lazy.BLOCK_BYTES = piece_bytes
        try:
            yield dataclasses.replace(x, data=FileArray(path, read_npy, x.data.shape, chunk=chunk))
        finally:
            lazy.BLOCK_BYTES = before
            close_files()
