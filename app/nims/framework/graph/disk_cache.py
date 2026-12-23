"""Results of RAM blocks with "Keep on disk": arrays as .npy files and the rest as JSON, opened back as
copy-on-write memory maps (blocks below may change the arrays in memory; the files stay as written). The result
then takes almost no memory; the computer reads the parts that are used from the file.

Where: <cache root>/<process id>/<block id>/<n>/ . The cache root is the project folder's `cache` folder
(set_workspace_source: the GUI tells where the workspace is), or %TEMP%/nims_cache while the workspace is
unsaved. Nothing is kept for later (keep results with a Save block): a block's files are deleted when its result
is replaced or cleared, when the block is deleted, and when the app closes (remove_own); folders left by an app
that did not close normally (its process is gone) are deleted the next time a cache root is used (sweep).
On Windows a file that is still open (a memory map something still uses) cannot be deleted: it is left for the
next sweep.

Disk input of a block (write_input): a signal computed when read (ComputedArray) is copied to <folder>/data.npy
in time pieces and handed on as a FileArray reading that copy (part by part, never whole).

A recording still in its file (FileArray) is copied in time pieces, never read whole. Before writing, the free
disk space is checked (NotEnoughDisk). location_warning() says when the cache folder is on a network drive or in a
synced folder (OneDrive, Dropbox, …), where writing gigabytes is slow and fills the sync.
"""
from __future__ import annotations

import ctypes
import itertools
import json
import os
import shutil
import sys
import tempfile

import numpy as np

from nims.framework.core import garbage
from nims.framework.core.memory_guard import format_bytes
from nims.framework.datatype.base import DATA_TYPES, to_jsonable
from nims.framework.datatype.lazy import FileArray, LazyArray, close_files, open_file

DIR_NAME = "cache"
DISK_MARGIN = 1024 ** 3        # keep this much of the disk free
SYNC_NAMES = ("onedrive", "dropbox", "google drive", "googledrive", "icloud", "box sync", "nextcloud")

_ws_path = lambda: None        # noqa: E731  (set by the GUI)
_swept: set[str] = set()
_counter = itertools.count(1)


class NotEnoughDisk(OSError):
    """A result was not written: the disk is (almost) full."""


def set_workspace_source(fn):
    """fn() -> the open workspace's path (None while unsaved)."""
    global _ws_path
    _ws_path = fn


def root() -> str:
    ws = _ws_path()
    base = os.path.join(os.path.dirname(os.path.abspath(ws)), DIR_NAME) if ws else \
        os.path.join(tempfile.gettempdir(), "nims_cache")
    if base not in _swept:
        _swept.add(base)
        sweep(base)
    return base


def own_dir(base: str | None = None) -> str:
    return os.path.join(base or root(), str(os.getpid()))


def new_folder(block_id: str) -> str:
    """A fresh folder for one result of a block."""
    path = os.path.join(own_dir(), block_id, str(next(_counter)))
    os.makedirs(path, exist_ok=True)
    return path


# writing / reading -----------------------------------------------------------------------------------------
def _array_bytes(arrays: dict) -> int:
    return sum(int(a.nbytes) for a in arrays.values())


def check_space(nbytes: int, folder: str):
    free = shutil.disk_usage(folder).free
    if nbytes > free - DISK_MARGIN:
        raise NotEnoughDisk(f"Keeping this result on disk needs {format_bytes(nbytes)}, but {folder} has only "
                            f"{format_bytes(max(0, free - DISK_MARGIN))} free (1 GB is kept free). Free some "
                            "disk space, or turn off Keep on disk for this RAM block.")


def write(obj, folder: str):
    """Write `obj`'s arrays and information into `folder`; returns the object opened back from there (memory maps)."""
    arrays = obj._arrays()
    os.makedirs(folder, exist_ok=True)
    check_space(_array_bytes(arrays), folder)
    names = {}
    for i, (key, a) in enumerate(arrays.items()):
        name = f"a{i}.npy"
        path = os.path.join(folder, name)
        if isinstance(a, LazyArray):   # a recording still in its file: copied piece by piece
            out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=a.shape)
            for s, e in a.blocks():
                out[:, s:e] = a.read(None, s, e)
            out.flush()
            del out
        else:
            a = np.asarray(a)
            if a.dtype == object:
                raise ValueError(f"This result cannot be kept on disk ('{key}' holds Python objects): turn off "
                                 "Keep on disk for this RAM block.")
            np.save(path, a, allow_pickle=False)
        names[key] = name
    meta = dict(obj._meta(), kind=obj.kind)
    with open(os.path.join(folder, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump({"meta": to_jsonable(meta, max_items=100000), "arrays": names}, fh)
    return read(folder)


def _open_npy(path: str):
    return np.load(path, mmap_mode="r")


def read_npy(path: str, rows, start: int, stop: int) -> np.ndarray:
    """Part of a (channels, samples) .npy copy — FileArray's read function."""
    part = open_file(path, _open_npy)[:, start:stop]
    return np.array(part if rows is None else part[rows], np.float32)


def write_input(value, folder: str):
    """`value` (a data object whose `data` is a LazyArray) with its samples copied to `folder`/data.npy, part by
    part; returned with `data` reading that copy."""
    data = value.data
    os.makedirs(folder, exist_ok=True)
    check_space(int(data.nbytes), folder)
    path = os.path.join(folder, "data.npy")
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=data.shape)
    for s, e in data.blocks():
        out[:, s:e] = data.read(None, s, e)
    out.flush()
    del out
    import dataclasses
    return dataclasses.replace(value, data=FileArray(path, read_npy, data.shape))


def copy_exists(folder: str) -> bool:
    return os.path.exists(os.path.join(folder, "data.npy"))


def remove_input(folder: str) -> bool:
    close_files(os.path.join(folder, "data.npy"))
    return remove(folder)


def read(folder: str):
    with open(os.path.join(folder, "meta.json"), encoding="utf-8") as fh:
        d = json.load(fh)
    arrays = {}
    for key, name in d["arrays"].items():
        path = os.path.join(folder, name)
        try:
            arrays[key] = np.load(path, mmap_mode="c", allow_pickle=False)
        except ValueError:   # an empty array cannot be mapped
            arrays[key] = np.load(path, allow_pickle=False)
    meta = d["meta"]
    return DATA_TYPES[meta.pop("kind")]._from_saved(arrays, meta)


# deleting ----------------------------------------------------------------------------------------------------
def remove(folder: str | None) -> bool:
    """Delete a result folder (and its block folder when empty). False when a file is still in use (left for the
    next sweep)."""
    if not folder or not os.path.exists(folder):
        return True
    garbage.collect()   # memory maps nothing uses any more are closed now
    shutil.rmtree(folder, ignore_errors=True)
    parent = os.path.dirname(folder)
    try:
        if os.path.isdir(parent) and not os.listdir(parent):
            os.rmdir(parent)
    except OSError:
        pass
    return not os.path.exists(folder)


def remove_own():
    """The app closes: delete this process's folders under every cache root used."""
    garbage.collect()
    for base in list(_swept):
        shutil.rmtree(own_dir(base), ignore_errors=True)


def _alive(pid: int) -> bool:
    try:
        import psutil
        return psutil.pid_exists(pid)
    except Exception:
        pass
    if sys.platform == "win32":
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return code.value == 259                  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def sweep(base: str):
    """Delete the folders of processes that no longer run (an app that did not close normally)."""
    if not os.path.isdir(base):
        return
    for name in os.listdir(base):
        if name.isdigit() and int(name) != os.getpid() and not _alive(int(name)):
            shutil.rmtree(os.path.join(base, name), ignore_errors=True)


# sizes and places --------------------------------------------------------------------------------------------
def folder_bytes(folder: str | None) -> int:
    if not folder or not os.path.isdir(folder):
        return 0
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(folder) for f in fs)


def location_warning(path: str) -> str:
    """Why `path` is a bad place for large temporary files ("" when nothing is found)."""
    low = os.path.abspath(path).lower()
    for name in SYNC_NAMES:
        if name in low:
            return f"{path} is in a synced folder ({name.title()}): every result would be uploaded."
    if sys.platform == "win32":
        try:
            drive = os.path.splitdrive(os.path.abspath(path))[0] + "\\"
            if low.startswith("\\\\") or ctypes.windll.kernel32.GetDriveTypeW(drive) == 4:   # DRIVE_REMOTE
                return f"{path} is on a network drive: writing large results there is slow."
        except Exception:
            pass
    return ""
