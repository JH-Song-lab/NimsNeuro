"""Code approval (Qt-free): a block that runs code written into it (the Python block) runs only code this PC's user
has seen and approved.

    approved   %LOCALAPPDATA%/NIMS Neuro/approved_code.json (or $NIMS_APPROVAL_FILE): fingerprints only

What is approved is the code itself (SHA-256 of its text, line endings ignored), not a block or a file: a workspace,
package or template from someone else cannot bring its own approval, and code changed by one character needs approval
again. The record stays on this PC and is never written into a workspace.

Approved without asking:
  * code the user writes or changes in the app's code window (the window approves it when it is written to the block);
  * the app's own code: built-in defaults and examples (register_builtin), and the examples shipped in the app's
    examples folder (approved when one is opened, graph/examples.py).
A block whose code is not approved does not run (Live, Run, For each workers); the blocks below it stop with the
reason. Blocks declare it with @processor(..., needs_approval="<name of the code parameter>").
"""
from __future__ import annotations

import hashlib
import json
import os
import threading

ENV = "NIMS_APPROVAL_FILE"

_lock = threading.Lock()
_cache: dict = {"path": None, "mtime": None, "hashes": set()}
_builtin: set[str] = set()


class NotApproved(ValueError):
    """The code of a block has not been approved on this PC."""


def store_path() -> str:
    p = os.environ.get(ENV)
    if p:
        return p
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    return os.path.join(base, "NIMS Neuro", "approved_code.json")


def fingerprint(code: str) -> str:
    """SHA-256 of the code; \\r\\n and \\n count the same."""
    text = str(code or "").replace("\r\n", "\n").replace("\r", "\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def register_builtin(*codes: str):
    """Code that ships with the app (a block's default, its examples menu): approved everywhere."""
    _builtin.update(fingerprint(c) for c in codes)


def _approved() -> set[str]:
    """The fingerprints on disk (read again when the file changed, e.g. approved in another process)."""
    path = store_path()
    try:
        mtime = os.stat(path).st_mtime_ns
    except OSError:
        mtime = None
    if _cache["path"] != path or _cache["mtime"] != mtime:
        hashes: set[str] = set()
        if mtime is not None:
            try:
                with open(path, encoding="utf-8") as f:
                    hashes = set((json.load(f) or {}).get("approved") or {})
            except (OSError, ValueError, AttributeError):
                hashes = set()
        _cache.update(path=path, mtime=mtime, hashes=hashes)
    return _cache["hashes"]


def is_approved(code: str) -> bool:
    h = fingerprint(code)
    if h in _builtin:
        return True
    with _lock:
        return h in _approved()


def approve(code: str, what: str = ""):
    """Approve this code on this PC (written to the record at once)."""
    h = fingerprint(code)
    if h in _builtin:
        return
    path = store_path()
    with _lock:
        data = {"approved": {}}
        try:
            with open(path, encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict) and isinstance(loaded.get("approved"), dict):
                data = loaded
        except (OSError, ValueError):
            pass
        if h in data["approved"]:
            return
        first = next((s.strip() for s in str(code).splitlines() if s.strip() and not s.strip().startswith("#")), "")
        data["approved"][h] = {"what": what, "first line": first[:80]}
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1, ensure_ascii=False)
        os.replace(tmp, path)
        _cache["mtime"] = None   # read again next time


def code_of(node) -> str | None:
    """The code a block runs, if it is a block that needs approval (else None)."""
    spec = getattr(node, "spec", None)
    field = getattr(spec, "needs_approval", None) if spec is not None else None
    params = getattr(node, "params", None)
    return str(getattr(params, field, "") or "") if field and params is not None else None


def unapproved(nodes) -> list:
    """The blocks among `nodes` whose code is not approved."""
    out = []
    for n in nodes:
        code = code_of(n)
        if code is not None and not is_approved(code):
            out.append(n)
    return out


def approve_all(nodes, what: str = ""):
    for n in nodes:
        code = code_of(n)
        if code is not None:
            approve(code, what)


def check(node):
    """Raise NotApproved when the block's code needs approval and has none."""
    code = code_of(node)
    if code is not None and not is_approved(code):
        raise NotApproved("This Python block's code has not been approved on this PC (it may come from someone "
                          "else's workspace). Double-click the block, read the code and press 'Approve and run'.")


__all__ = ["ENV", "NotApproved", "approve", "approve_all", "check", "code_of", "fingerprint", "is_approved",
           "register_builtin", "store_path", "unapproved"]
