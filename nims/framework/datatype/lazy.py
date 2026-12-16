"""Samples that are made only when used, in the place of SignalData.data: LazyArray, which is either
  * FileArray      samples that stay in their file (a reader returns it), or
  * ComputedArray  samples computed from another LazyArray piece by piece when they are read (a block that works
                   in pieces returns it, @processor(stream="chunk" / "two_pass"): see ComputedArray).
Type checks use LazyArray; everything below holds for both.

A reader that can read part of a file returns

    SignalData(data=FileArray(path, read_part, shape=(n_channels, n_samples), args={...}, chunk=...), ...)

instead of reading every sample. `read_part` is a module-level function (so it can be sent to worker processes):

    read_part(path, rows, start, stop, **args) -> array (len(rows), stop - start), float32, in µV

rows: numpy int array of the file's channel rows, or None for every channel. start / stop: samples of the file.
`chunk`: samples per stored chunk of the file (HDF5), so long reads follow the file's own blocks.
open_file(path, opener) keeps a few files open per process (the reader's read_part calls it), and
close_files(path) closes them (writing over a file that is open for reading fails on Windows).

What a FileArray answers at once: shape, ndim, dtype (float32), size, nbytes (its size once read), len().
    arr[rows, cols]       reads that part only (numpy indexing: ints, slices with steps, lists / masks of rows)
    arr.view(rows=, start=, stop=)
                          the same file, fewer channels / a shorter part; nothing is read
    arr.blocks()          [(start, stop)] time pieces following the file's own blocks, for reading it all in pieces
    arr.sample()          a few dozen short parts spread over the recording, for rough estimates (spacing, range)
    np.asarray(arr), arithmetic, any other ndarray attribute (arr.T, arr.mean(), …)
                          read everything (memory is checked first, nims/framework/core/memory_guard.py)
Pickled, it carries the file location and the reading settings only.

Blocks receive FileArray only when they say they can (@processor(..., lazy=True)); for every other block the
engine reads the input first (nims/framework/graph/engine.py), so block code keeps getting numpy arrays.

settle(value) decides once, for every reader's result (nims/framework/core/registry.py, reader()), whether the
file is read at once: when its samples take at most half of the memory that may be used now (memory_guard.usable)
it is read straight away, exactly as before, and nothing downstream sees a FileArray.
"""
from __future__ import annotations

import dataclasses
import inspect
import os
import threading
from collections import OrderedDict

import numpy as np
from numpy.lib.mixins import NDArrayOperatorsMixin

from nims.framework.core import memory_guard

BLOCK_BYTES = 64 * 1024 ** 2   # one read of a long part: about this much of the file at a time
MAX_OPEN = 8                   # files kept open per process

_open: OrderedDict = OrderedDict()
_open_lock = threading.Lock()


# open files ------------------------------------------------------------------------------------------------
def _key(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def open_file(path: str, opener):
    """The open file `opener(path)` returned before (kept open, reopened when the file changed on disk)."""
    # a function by its name; anything else (functools.partial with the file's layout) by what it holds
    how = f"{opener.__module__}.{opener.__qualname__}" if inspect.isfunction(opener) else repr(opener)
    key = (how, _key(path))
    mtime = os.stat(path).st_mtime_ns
    with _open_lock:
        item = _open.get(key)
        if item is not None and item[0] == mtime:
            _open.move_to_end(key)
            return item[1]
        if item is not None:
            _close(_open.pop(key)[1])
        handle = opener(path)
        _open[key] = (mtime, handle)
        while len(_open) > MAX_OPEN:
            _close(_open.popitem(last=False)[1][1])
        return handle


def close_files(path: str | None = None):
    """Close the open files kept by open_file (all, or those of one path)."""
    with _open_lock:
        for key in [k for k in _open if path is None or k[1] == _key(path)]:
            _close(_open.pop(key)[1])


def _close(handle):
    if isinstance(handle, np.memmap):
        # never close a memory map by force: a part of it still being read (another thread) would crash Python.
        # Letting go of it closes it as soon as nothing uses it any more.
        return
    close = getattr(handle, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


# the array -------------------------------------------------------------------------------------------------
class LazyArray(NDArrayOperatorsMixin):
    """(n_channels, n_samples) float32 samples made only when used: read from a file (FileArray) or computed from
    another such array, piece by piece (ComputedArray). A view (rows, start, stop) of a whole ("base") array.
    Subclasses give _raw(rows, a, b) (base rows or None, base samples) and _new(rows, start, stop) (a view)."""

    ndim = 2
    dtype = np.dtype(np.float32)
    itemsize = 4

    def _init_view(self, shape, chunk, rows, start, stop):
        self.file_shape = (int(shape[0]), int(shape[1]))   # the base array's shape
        self.chunk = int(chunk) if chunk else None
        self.rows = None if rows is None else np.asarray(rows, np.int64).ravel()
        self.start = int(start)
        self.stop = self.file_shape[1] if stop is None else int(stop)

    def _raw(self, rows, a: int, b: int) -> np.ndarray:
        raise NotImplementedError

    def _new(self, rows, start: int, stop: int) -> "LazyArray":
        raise NotImplementedError

    @property
    def name(self) -> str:
        return "data"

    # what is known without reading ---------------------------------------------------------------------
    @property
    def shape(self) -> tuple[int, int]:
        n_rows = self.file_shape[0] if self.rows is None else len(self.rows)
        return n_rows, max(0, self.stop - self.start)

    @property
    def size(self) -> int:
        return self.shape[0] * self.shape[1]

    @property
    def nbytes(self) -> int:
        return self.size * self.itemsize

    def __len__(self):
        return self.shape[0]

    def __repr__(self):
        return (f"{type(self).__name__}({self.name!r}, shape={self.shape}, "
                f"{memory_guard.format_bytes(self.nbytes)} when read)")

    # nothing read ---------------------------------------------------------------------------------------
    def view(self, rows=None, start: int | None = None, stop: int | None = None) -> "LazyArray":
        """The same samples with fewer channels (rows: int array / list / slice / mask of this array's rows) and/or
        a shorter part (start / stop: samples of this array). Nothing is read."""
        n_rows, n = self.shape
        file_rows = self.rows
        if rows is not None:
            picked = np.atleast_1d(np.arange(n_rows)[rows])   # slices, lists, masks; bounds checked
            file_rows = picked if self.rows is None else self.rows[picked]
        a, b, _ = slice(start, stop).indices(n)
        return self._new(file_rows, self.start + a, self.start + max(a, b))

    def blocks(self, max_bytes: int | None = None) -> list[tuple[int, int]]:
        """[(start, stop)] samples of this array covering it in reads of about max_bytes (default BLOCK_BYTES) of
        the file, the borders on the file's own chunk borders when it has chunks."""
        max_bytes = BLOCK_BYTES if max_bytes is None else max_bytes
        step = max(1, int(max_bytes) // max(1, self.file_shape[0] * self.itemsize))
        if self.chunk:
            step = max(self.chunk, step // self.chunk * self.chunk)
        out, a = [], self.start
        while a < self.stop:
            b = min(self.stop, (a // step + 1) * step)
            out.append((a - self.start, b - self.start))
            a = b
        return out

    def sample(self, total: int = 20_000, pieces: int = 32, rows=None) -> np.ndarray:
        """A rough picture of the whole recording for spacing / range estimates: `pieces` short parts spread evenly
        over it, side by side (about `total` samples per channel). Only those parts are read."""
        n = self.shape[1]
        if n <= total:
            return self.read(rows)
        length = max(1, total // pieces)
        starts = np.linspace(0, n - length, pieces).astype(np.int64)
        return np.concatenate([self.read(rows, int(a), int(a) + length) for a in starts], axis=1)

    # reading ---------------------------------------------------------------------------------------------
    def _file_rows(self, rows):
        """File rows for rows of this array (None = all of the file's rows)."""
        if rows is None:
            return self.rows
        return np.asarray(rows, np.int64) if self.rows is None else self.rows[np.asarray(rows, np.int64)]

    def read(self, rows=None, start: int = 0, stop: int | None = None, step: int = 1) -> np.ndarray:
        """Samples start..stop (every `step`-th) of `rows` (int array of this array's rows; None = all), float32.
        Long parts are read block by block, so only the result is held."""
        n = self.shape[1]
        stop = n if stop is None else min(int(stop), n)
        start = max(0, int(start))
        step = max(1, int(step))
        file_rows = self._file_rows(rows)
        n_rows = self.file_shape[0] if file_rows is None else len(file_rows)
        if file_rows is not None and len(file_rows) == self.file_shape[0] \
                and np.array_equal(file_rows, np.arange(self.file_shape[0])):
            file_rows = None
        count = len(range(start, stop, step))
        out_bytes = n_rows * count * self.itemsize
        memory_guard.require(out_bytes, f"Reading {self.name}")
        out = np.empty((n_rows, count), np.float32)
        if count == 0 or n_rows == 0:
            return out
        k = 0
        for a, b in self.blocks():
            a, b = max(a, start), min(b, stop)
            if b <= a:
                continue
            first = a + (-(a - start)) % step     # first sample of this block on the step grid
            if first >= b:
                continue
            part = self._raw(file_rows, self.start + first, self.start + b)
            part = np.asarray(part, np.float32).reshape(n_rows, b - first)[:, ::step]
            out[:, k:k + part.shape[1]] = part
            k += part.shape[1]
        return out

    def __getitem__(self, key) -> np.ndarray:
        """numpy indexing; reads only the part asked for."""
        if not isinstance(key, tuple):
            key = (key,)
        if any(k is Ellipsis for k in key):
            i = next(i for i, k in enumerate(key) if k is Ellipsis)
            key = key[:i] + (slice(None),) * (2 - len(key) + 1) + key[i + 1:]
        if len(key) > 2:
            raise IndexError(f"too many indices for a 2-D {type(self).__name__}: {len(key)}")
        rk, ck = (tuple(key) + (slice(None), slice(None)))[:2]
        n_rows, n = self.shape
        if isinstance(rk, np.ndarray) and rk.ndim == 2 and isinstance(ck, np.ndarray) and ck.ndim == 2 \
                and rk.shape[1] == 1 and ck.shape[0] == 1:   # x[np.ix_(rows, cols)]
            return self.take(np.arange(n_rows)[rk.ravel()], np.arange(n)[ck.ravel()])
        squeeze_row = isinstance(rk, (int, np.integer))
        rows = np.atleast_1d(np.arange(n_rows)[rk])
        if rows.ndim != 1:
            return np.asarray(self)[key]     # other fancy indexing: read everything (memory checked)
        if isinstance(ck, (int, np.integer)):
            c = int(ck) + (n if ck < 0 else 0)
            if not 0 <= c < n:
                raise IndexError(f"index {ck} is out of bounds for axis 1 with size {n}")
            out = self.read(rows, c, c + 1)[:, 0]
        elif isinstance(ck, slice):
            a, b, s = ck.indices(n)
            if s > 0:
                out = self.read(rows, a, b, s)
            else:   # backwards: read forwards, then reverse
                idx = range(a, b, s)
                out = self.read(rows, idx[-1], idx[0] + 1, -s)[:, ::-1] if len(idx) else \
                    np.empty((len(rows), 0), np.float32)
        else:
            cols = np.arange(n)[ck]
            if cols.ndim != 1:
                return np.asarray(self)[key]
            out = self.take(rows, cols)
        return out[0] if squeeze_row else out

    def take(self, rows, cols) -> np.ndarray:
        """Samples at `cols` (any order, may be spread over the whole recording) of `rows` (None = all), float32:
        read piece by piece, so only the pieces holding them pass through memory, one at a time."""
        cols = np.asarray(cols, np.int64).ravel()
        n_rows = self.shape[0] if rows is None else len(np.atleast_1d(rows))
        out = np.empty((n_rows, len(cols)), np.float32)
        if not len(cols):
            return out
        memory_guard.require(out.nbytes, f"Reading {self.name}")
        order = np.argsort(cols, kind="stable")
        sorted_cols = cols[order]
        for a, b in self.blocks():
            i, j = np.searchsorted(sorted_cols, [a, b])
            if j <= i:
                continue
            lo, hi = int(sorted_cols[i]), int(sorted_cols[j - 1]) + 1
            part = self.read(rows, lo, hi)
            out[:, order[i:j]] = part[:, sorted_cols[i:j] - lo]
        return out

    def __array__(self, dtype=None, copy=None):
        a = self.read()
        return a if dtype is None else a.astype(dtype, copy=False)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        inputs = tuple(np.asarray(x) if isinstance(x, LazyArray) else x for x in inputs)
        if "out" in kwargs:
            kwargs["out"] = tuple(np.asarray(x) if isinstance(x, LazyArray) else x for x in kwargs["out"])
        return getattr(ufunc, method)(*inputs, **kwargs)

    def __getattr__(self, name):
        # any other ndarray attribute (T, astype, mean, copy, …): read everything, then use it
        if name.startswith("_") or not hasattr(np.ndarray, name):
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
        return getattr(np.asarray(self), name)


class FileArray(LazyArray):
    """Samples read from a file by the reader's module-level read_part(path, rows, a, b, **args) (module docstring)."""

    def __init__(self, path: str, read, shape, args: dict | None = None, chunk: int | None = None,
                 rows=None, start: int = 0, stop: int | None = None):
        self.path = path
        self.read_part = read
        self.args = dict(args or {})
        self._init_view(shape, chunk, rows, start, stop)

    @property
    def name(self) -> str:
        return os.path.basename(str(self.path))

    def _raw(self, rows, a, b):
        return self.read_part(self.path, rows, a, b, **self.args)

    def _new(self, rows, start, stop):
        return FileArray(self.path, self.read_part, self.file_shape, self.args, self.chunk, rows, start, stop)


class ComputedArray(LazyArray):
    """Samples computed from another LazyArray when they are read: a block that works piece by piece (stream="chunk"
    / "two_pass") returns one of these instead of computing everything.

        ComputedArray(source, compute, shape, params={...}, chunk=..., name="Frequency filter")
        compute(source, rows, a, b, **params) -> float32 (len(rows) or all rows, b - a)

    `compute` is a module-level function (so the array can go to worker processes); it reads from `source` what it
    needs for samples a..b (with whatever margin), rows None = every output row. `chunk`: pieces are cut on
    multiples of it (e.g. the block's own computing step, so each piece is computed exactly as the whole-signal
    code computes it). The same piece read again is computed again (no cache)."""

    def __init__(self, source, compute, shape, params: dict | None = None, chunk: int | None = None,
                 rows=None, start: int = 0, stop: int | None = None, name: str = "computed"):
        self.source = source
        self.compute = compute
        self.params = dict(params or {})
        self._name = name
        self._init_view(shape, chunk, rows, start, stop)

    @property
    def name(self) -> str:
        return self._name

    def _raw(self, rows, a, b):
        return self.compute(self.source, rows, a, b, **self.params)

    def _new(self, rows, start, stop):
        return ComputedArray(self.source, self.compute, self.file_shape, self.params, self.chunk, rows, start, stop,
                             self._name)

    def files(self) -> list[str]:
        """Paths of the files this array reads in the end."""
        src = self.source
        return src.files() if isinstance(src, ComputedArray) else [src.path] if isinstance(src, FileArray) else []


# data objects holding FileArrays ---------------------------------------------------------------------------
def _parts(value):
    """(holder, field name, LazyArray) of every LazyArray in a data object (also in lists / dicts of them)."""
    if isinstance(value, LazyArray):
        yield None, None, value
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _parts(v)
    elif isinstance(value, dict):
        for v in value.values():
            yield from _parts(v)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for f in dataclasses.fields(value):
            v = getattr(value, f.name, None)
            if isinstance(v, LazyArray):
                yield value, f.name, v


def files_exist(value) -> bool:
    """Whether every file the samples still in files come from is there (a copy on disk may have been deleted)."""
    for _h, _f, a in _parts(value):
        paths = a.files() if isinstance(a, ComputedArray) else [a.path] if isinstance(a, FileArray) else []
        if any(isinstance(p, str) and p and not os.path.exists(p) for p in paths):
            return False
    return True


def has_lazy(value) -> bool:
    """Whether a value (data object, list or dict of them) holds samples that are still in a file."""
    return next(_parts(value), None) is not None


def lazy_bytes(value) -> int:
    """Bytes the samples still in files would take once read."""
    return sum(a.nbytes for _h, _f, a in _parts(value))


def materialize(value):
    """The value with every LazyArray read (data objects are copied; the value itself is not changed)."""
    if isinstance(value, LazyArray):
        return value.read()
    if isinstance(value, list):
        return [materialize(v) for v in value]
    if isinstance(value, tuple):
        return tuple(materialize(v) for v in value)
    if isinstance(value, dict):
        return {k: materialize(v) for k, v in value.items()}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        changes = {f.name: getattr(value, f.name).read() for f in dataclasses.fields(value)
                   if isinstance(getattr(value, f.name, None), LazyArray)}
        return dataclasses.replace(value, **changes) if changes else value
    return value


def settle(value):
    """A reader's result as NIMS keeps it: read at once when it takes at most half of the usable memory
    (or when the free memory is unknown), else left in the file."""
    if not has_lazy(value):
        return value
    room = memory_guard.usable()
    if room is None or lazy_bytes(value) <= room / 2:
        paths = {p for _h, _f, a in _parts(value) for p in (a.files() if isinstance(a, ComputedArray) else
                                                              [a.path] if isinstance(a, FileArray) else [])}
        out = materialize(value)
        for path in paths:   # read whole: the file need not stay open (Windows would keep it locked)
            close_files(path)
        return out
    return value
