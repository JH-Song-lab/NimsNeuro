"""Pack a workspace with every file it links to into one .nimspkg (zip), and unpack it.

The workspace file itself only stores paths; a package is how to hand the whole
thing (raw recordings + saved results + graph) to someone else.
"""
from __future__ import annotations

import json
import os
import zipfile

from .serialize import WS_FORMAT, WS_VERSION, Workspace, iter_paths, map_paths

PKG_EXT = ".nimspkg"
PKG_WS_NAME = "workspace.nimsws"

# files that must sit next to a data file (same stem unless noted) for it to be readable
COMPANIONS = {".dat": [".json", "params.py", "channel_positions.npy", "channel_map.npy"],   # Kilosort: positions
              ".vhdr": [".eeg", ".vmrk"], ".set": [".fdt"],
              ".bin": [".meta"],
              **{f".ns{k}": [".nev"] + [f".ns{j}" for j in range(1, 10)] for k in range(1, 10)}}
# Blackrock: the .nev (events, units) and the recording's other rates (.ns<k>, extra outputs of the reader)
EVENTS_SIDECAR = ".events.csv"      # NIMS events next to any recording ("<name>.events.csv", CSV reader / writer)


def companions(path: str) -> list[str]:
    """Existing companion files of `path` (e.g. the .json sidecar of a .dat, the .nev of a Blackrock .ns5)."""
    stem, ext = os.path.splitext(path)
    out = []
    for c in COMPANIONS.get(ext.lower(), []) + [EVENTS_SIDECAR]:
        cand = os.path.join(os.path.dirname(path), c) if not c.startswith(".") else stem + c
        if os.path.isfile(cand) and os.path.normcase(cand) != os.path.normcase(path):
            out.append(cand)
    return out


def _frames_as_file_lists(graph_dict: dict) -> dict:
    """For-each frames that take a folder pattern list the files it finds now instead (recursive): the folder does
    not travel with the package, the files do."""
    from .nodes.foreach_node import expand_pattern
    for n in graph_dict.get("nodes", []):
        if n.get("type") == "foreach" and n.get("mode", "pattern") == "pattern" and n.get("pattern"):
            n["mode"], n["files"], n["pattern"] = "files", expand_pattern(n["pattern"]), ""
        if isinstance(n.get("inner"), dict):
            _frames_as_file_lists(n["inner"])
    return graph_dict


def pack(ws: Workspace, out_path: str, log=print) -> dict:
    """Write a package. Returns {"files": n, "missing": [paths]}."""
    graph_dict = _frames_as_file_lists(ws.graph.to_dict())  # in-memory paths are absolute
    mapping: dict[str, str] = {}
    missing: list[str] = []
    used_names: set[str] = set()

    def arc_name(path: str) -> str:
        base = os.path.basename(os.path.normpath(path)) or "data"
        if companions(path):  # own folder, so companion names (referenced inside headers) stay valid
            stem = os.path.splitext(base)[0]
            folder, k = stem, 1
            while f"{folder}/".lower() in used_names:
                folder, k = f"{stem}_{k}", k + 1
            used_names.add(f"{folder}/".lower())
            return f"data/{folder}/{base}"
        name, k = base, 1
        while name.lower() in used_names:
            stem, ext = os.path.splitext(base)
            name, k = f"{stem}_{k}{ext}", k + 1
        used_names.add(name.lower())
        return f"data/{name}"

    for n in iter_paths(graph_dict):
        p = os.path.normpath(n["path"])
        if p not in mapping:
            mapping[p] = arc_name(p)

    n_files = 0
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as z:
        for src, arc in mapping.items():
            if os.path.isdir(src):
                for root, _, files in os.walk(src):
                    for fn in files:
                        full = os.path.join(root, fn)
                        rel = os.path.relpath(full, src).replace("\\", "/")
                        z.write(full, f"{arc}/{rel}")
                        n_files += 1
            elif os.path.isfile(src):
                z.write(src, arc)
                n_files += 1
                for comp in companions(src):
                    z.write(comp, f"{os.path.dirname(arc)}/{os.path.basename(comp)}")
                    n_files += 1
            else:  # e.g. a Save block that was never run: keep the slot, no file
                missing.append(src)
        rewritten = map_paths(graph_dict, lambda p: mapping.get(os.path.normpath(p), p))
        ws_dict = {"format": WS_FORMAT, "version": WS_VERSION, "graph": rewritten}
        z.writestr(PKG_WS_NAME, json.dumps(ws_dict, indent=2, ensure_ascii=False))
        z.writestr("manifest.json", json.dumps({"files": mapping, "missing": missing}, indent=2,
                                               ensure_ascii=False))
    log(f"packed {n_files} files into {out_path}")
    return {"files": n_files, "missing": missing}


def unpack(pkg_path: str, dest_dir: str) -> str:
    """Extract a package into dest_dir and return the path of its workspace file."""
    dest = os.path.abspath(dest_dir)
    os.makedirs(dest, exist_ok=True)
    with zipfile.ZipFile(pkg_path) as z:
        for info in z.infolist():
            target = os.path.abspath(os.path.join(dest, info.filename))
            if os.path.commonpath([dest, target]) != dest:  # zip-slip guard
                raise ValueError(f"Unsafe path in package: {info.filename}")
        z.extractall(dest)
    ws_path = os.path.join(dest, PKG_WS_NAME)
    if not os.path.exists(ws_path):
        raise ValueError("Package has no workspace file.")
    return ws_path
