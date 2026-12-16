"""Batch format conversion: read any supported file, write it with any writer.

    from nims.framework.io.convert import convert
    convert("rec.rhs", "rec.nwb")                     # format from the destination extension
    convert("rec.rhs", "out/rec", format="NWB")       # extension added from the format
    convert("rec.rhs", "rec.dat", dtype="float32")    # writer options

    python -m nims.framework.io.convert rec.rhs rec.nwb [--format NWB]

NWB is the recommended target (standard, lossless for NIMS data, readable by pynwb,
SpikeInterface, MNE-BIDS pipelines, ...).
"""
from __future__ import annotations

import argparse
import os
import sys

from nims.framework.core.registry import load_plugins
from nims.framework.io.writer_registry import WRITERS, find_writer, load_writers

RECOMMENDED = "NWB"


def read_any(path: str):
    """The recording in a file or a folder recording (TDT block, SpikeGLX / Open Ephys folder …). A reader with
    several outputs (signal + units, one signal per rate) gives its main one ("out")."""
    load_plugins()
    from nims.framework.core.registry import READERS
    from nims.framework.graph.nodes.foreach_node import reader_for
    name = reader_for(path)
    spec = READERS.get(name) if name else None
    if spec is None:
        raise ValueError(f"No reader for {path!r}.")
    if spec.folder and os.path.isfile(path):
        path = os.path.dirname(path)
    value = spec.func(path)
    if isinstance(value, dict):
        value = value.get("out", next(iter(value.values())))
    return value


def convert(src_path: str, dst_path: str, format: str | None = None, **options) -> str:
    """Read `src_path` and write it to `dst_path` (format name or taken from its extension).

    Returns the written path (the extension follows the format)."""
    load_writers()
    spec = find_writer(format or dst_path)
    if spec is None:
        raise ValueError(f"Unknown format for {format or dst_path!r}; known: {', '.join(WRITERS)}")
    obj = read_any(src_path)
    return spec.write(obj, dst_path, **options)


def main(argv=None):
    load_writers()
    ap = argparse.ArgumentParser(prog="python -m nims.framework.io.convert", description="Convert recordings between formats.")
    ap.add_argument("src", nargs="+", help="input file(s)")
    ap.add_argument("dst", help="output file, or a folder when several inputs are given")
    ap.add_argument("--format", default=None, help=f"writer name ({', '.join(WRITERS)}); default from dst extension")
    args = ap.parse_args(argv)
    fmt = args.format or (None if len(args.src) == 1 else RECOMMENDED)
    for src in args.src:
        dst = args.dst
        if len(args.src) > 1 or os.path.isdir(dst):
            dst = os.path.join(dst, os.path.splitext(os.path.basename(os.path.normpath(src)))[0])
            fmt = fmt or RECOMMENDED
        out = convert(src, dst, format=fmt)
        print(f"{src} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
