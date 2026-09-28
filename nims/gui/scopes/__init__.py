"""Scopes (viewers), one per file. Every module in this package is imported by load_scopes()."""
from .registry import SCOPES, ScopeSpec, register_scope, scopes_for

_loaded = False


def load_scopes():
    global _loaded
    if not _loaded:
        _loaded = True
        from nims.core.registry import import_all
        import_all("nims.gui.scopes")
