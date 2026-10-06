"""Helpers shared by the Preprocess blocks (private module: not a block)."""
from __future__ import annotations

import numpy as np

from nims.data.annotations import good_mask

CATEGORY = "Preprocess"


def parse_labels(text: str) -> list[str]:
    """'stim, tone' -> ['stim', 'tone'] (empty text -> [])."""
    return [s.strip() for s in str(text or "").replace(";", ",").split(",") if s.strip()]


def parse_numbers(text: str, what: str) -> list[int]:
    """'1, 3 5' -> [1, 3, 5]; ranges '2-4' are allowed. Raises a readable ValueError."""
    out: list[int] = []
    for part in str(text or "").replace(";", ",").replace(" ", ",").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            if "-" in part[1:]:
                i = part.index("-", 1)
                a, b = int(part[:i]), int(part[i + 1:])
                out.extend(range(min(a, b), max(a, b) + 1))
            else:
                out.append(int(part))
        except ValueError:
            raise ValueError(f'{what}: cannot read "{part}" (use numbers like "1, 3" or "2-4").') from None
    return list(dict.fromkeys(out))


def clean_samples(x, max_samples: int) -> np.ndarray:
    """Indices of samples outside bad intervals, evenly thinned to at most `max_samples`."""
    idx = np.flatnonzero(good_mask(x)) if x.bad_intervals else np.arange(x.n_samples)
    if len(idx) > max_samples:
        idx = idx[np.linspace(0, len(idx) - 1, max_samples).astype(np.int64)]
    return idx


def find_channel(x, text: str) -> int:
    """Data row of a channel given by id ("3", "A-001") or name (case-insensitive)."""
    t = str(text).strip()
    for i, c in enumerate(x.channels):
        if str(c) == t:
            return i
    low = t.lower()
    for i, name in enumerate(x.channel_names):
        if str(name).strip().lower() == low and name != "":
            return i
    names = [x.channel_label(i) for i in range(min(x.n_channels, 12))]
    raise ValueError(f'Channel "{t}" not found. Use a channel id or name, e.g. {", ".join(names)}'
                     + (" ..." if x.n_channels > 12 else ""))


def per_channel(data: np.ndarray, fn, rows=None) -> np.ndarray:
    """float32 array with fn applied to each row (float64 work, one channel at a time)."""
    rows = range(data.shape[0]) if rows is None else rows
    out = [np.asarray(fn(np.asarray(data[i], np.float64)), np.float32) for i in rows]
    return np.stack(out) if out else np.zeros((0, data.shape[1]), np.float32)
