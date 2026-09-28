"""Channel selection by id text ("all", "1-8, 12") shared by blocks and scopes."""
from __future__ import annotations

from .params import parse_id_list


def select_rows(channels: list, text: str) -> list[int]:
    """Data row indices for the channel ids in `text` ("all" = every row)."""
    ids = parse_id_list(text)
    if ids is None:
        return list(range(len(channels)))
    index = {c: i for i, c in enumerate(channels)}
    missing = [c for c in ids if c not in index]
    if missing:
        raise ValueError(f"Unknown channel ids: {missing}")
    return [index[c] for c in ids]
