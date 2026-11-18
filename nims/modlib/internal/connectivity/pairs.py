"""Channel pair settings shared by the Coherence and Cross-correlation blocks (private: not a block).

    Channels    which channels take part (ticked from the input; nothing ticked = every good channel)
    Pairs       "All pairs"              every pair of those channels (A–B once, never A–A)
                "One channel vs others"  the reference channel with each of the others
                "Chosen pairs"           pairs ticked in a list of every possible pair ("1–2, 3–7")

Channels marked bad are always left out (with a warning), as are chosen pairs with a bad channel.
A pair is labelled "A–B" with the channel ids.
"""
from __future__ import annotations

from dataclasses import dataclass

from nims.framework.core.params import Pick, param, split_list
from nims.framework.core.warnings import warn
from nims.framework.datatype import SignalData
from nims.framework.core.pickers import channel_options

ALL, REF, PICKED = "All pairs", "One channel vs others", "Chosen pairs"
MODES = [ALL, REF, PICKED]
DASH = "–"
MAX_PAIR_OPTIONS = 5000


def pair_label(a, b) -> str:
    return f"{a}{DASH}{b}"


def chosen_rows(x, text: str, warn_bad: bool = True) -> list[int]:
    """Data rows of the ticked channels (all good channels when nothing is ticked), bad ones left out."""
    by_id = {str(c): i for i, c in enumerate(x.channels)}
    names = split_list(text)
    unknown = [n for n in names if n not in by_id]
    if unknown:
        raise ValueError(f"Unknown channel(s) {', '.join(unknown)}. "
                         f"Channels: {', '.join(map(str, x.channels[:40]))}")
    rows = sorted({by_id[n] for n in names}) if names else list(range(x.n_channels))
    bad = {str(c) for c in getattr(x, "bad_channels", [])}
    kept = [r for r in rows if str(x.channels[r]) not in bad]
    if warn_bad and len(kept) < len(rows):
        warn(f"Skipped {len(rows) - len(kept)} bad channel(s)")
    return kept


def _pair_options(inputs: dict, p) -> list[tuple[str, str]]:
    x = inputs.get("in")
    if not isinstance(x, SignalData):
        return []
    try:
        rows = chosen_rows(x, p.channels, warn_bad=False)
    except ValueError:
        rows = chosen_rows(x, "", warn_bad=False)
    out = []
    for k, i in enumerate(rows):
        for j in rows[k + 1:]:
            out.append((pair_label(x.channels[i], x.channels[j]),
                        f"{x.channel_label(i)} {DASH} {x.channel_label(j)}"))
            if len(out) >= MAX_PAIR_OPTIONS:
                return out
    return out


@dataclass
class PairFields:
    channels: str = param("", label="Channels", help="Channels taking part (nothing ticked = every good channel)",
                          pick=Pick("many", channel_options("in"), empty="all good", all_toggle=True))
    pair_mode: str = param(ALL, label="Pairs", choices=MODES,
                           help="Every pair, one reference channel with each of the others, or ticked pairs")
    reference: str = param("", label="Reference channel", help="Paired with each of the other channels",
                           pick=Pick("one", channel_options("in"), empty="(choose)"),
                           show=lambda p: p.pair_mode == REF)
    pairs: str = param("", label="Chosen pairs", help="Tick the channel pairs to compare",
                       pick=Pick("many", _pair_options, empty="(choose)"),
                       show=lambda p: p.pair_mode == PICKED)


def resolve_pairs(x: SignalData, p, what: str) -> tuple[list[int], list[tuple[int, int]], list[str]]:
    """(data rows used, pairs as indices into those rows, pair labels "A–B") for the settings `p`."""
    rows = chosen_rows(x, p.channels)
    ids = [str(x.channels[r]) for r in rows]
    if p.pair_mode == REF:
        ref = str(p.reference).strip()
        if not ref:
            raise ValueError(f"{what}: choose the reference channel.")
        if ref not in {str(c) for c in x.channels}:
            raise ValueError(f"{what}: reference channel {ref} is not in the data.")
        if ref in {str(c) for c in x.bad_channels}:
            raise ValueError(f"{what}: reference channel {ref} is marked bad.")
        if ref not in ids:
            rows.append(next(i for i, c in enumerate(x.channels) if str(c) == ref))
            ids.append(ref)
        k = ids.index(ref)
        pairs = [(k, j) for j in range(len(rows)) if j != k]
    elif p.pair_mode == PICKED:
        wanted = split_list(p.pairs)
        if not wanted:
            raise ValueError(f"{what}: tick the channel pairs to compare (Edit… → Chosen pairs).")
        all_ids = {str(c): i for i, c in enumerate(x.channels)}
        bad = {str(c) for c in x.bad_channels}
        rows, ids, pairs, skipped = [], [], [], []
        for item in wanted:
            parts = item.split(DASH)
            if len(parts) != 2 or parts[0] not in all_ids or parts[1] not in all_ids or parts[0] == parts[1]:
                raise ValueError(f"{what}: unknown pair {item}.")
            if parts[0] in bad or parts[1] in bad:
                skipped.append(item)
                continue
            for c in parts:
                if c not in ids:
                    ids.append(c)
                    rows.append(all_ids[c])
            pair = (ids.index(parts[0]), ids.index(parts[1]))
            if pair not in pairs:
                pairs.append(pair)
        if skipped:
            warn(f"{what}: skipped pair(s) with a bad channel: {', '.join(skipped)}")
    else:
        pairs = [(i, j) for i in range(len(rows)) for j in range(i + 1, len(rows))]
    if not pairs:
        raise ValueError(f"{what}: no channel pairs (at least two good channels are needed).")
    labels = [pair_label(x.channels[rows[a]], x.channels[rows[b]]) for a, b in pairs]
    return rows, pairs, labels


def pairs_text(p) -> str:
    """Short text of the pair settings for the block face."""
    chans = "all good channels" if not split_list(p.channels) else f"{len(split_list(p.channels))} channels"
    if p.pair_mode == REF:
        return f"{p.reference or '?'} vs others ({chans})"
    if p.pair_mode == PICKED:
        n = len(split_list(p.pairs))
        return f"{n} chosen pair{'s' if n != 1 else ''}"
    return f"all pairs of {chans}"
