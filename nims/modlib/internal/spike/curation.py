"""Analysis: manual curation of clustered spikes — the human check after automatic sorting.

Every change is an entry in an ordered edit list (kept in the block parameters, so it is saved with the
workspace, shown in the window and can be removed one by one):

    {"op": "delete", "ch": "3", "peaks": [12034, ...]}        wrong detections: removed from the output
    {"op": "move",   "ch": "3", "peaks": [...], "to": 2}       misassigned spikes: to another (or a new) cluster
    {"op": "merge",  "ch": "3", "clusters": [1, 2]}            one unit split in two: keeps the lowest number
    {"op": "split",  "ch": "3", "cluster": 1, "n": 2}          two units in one: KMeans on that cluster's PCA
                                                               (deterministic); the parts get new numbers
    {"op": "renumber", "ch": "3", "cluster": 16, "to": 3}      unit 16 is called 3 from here on; when 3 is
                                                               taken, the two units swap numbers (none merge)
    {"op": "realign", "ch": "3", "peaks": [...], "to": 0, "within_ms": 1.0}
                                  spikes detected at the wrong point: found again within ± within_ms where
                                  the recording matches unit `to`'s average best (realign.py), cut there and
                                  put in that unit; one that lands on another spike of the channel was a double
                                  detection and is removed. Needs the signal Spike Detection got (`signal`).
    {"op": "add", "ch": "3", "peaks": [...], "to": 0, "within_ms": 0.5}
                                  missed spikes (clicked in the raw trace): placed within ± within_ms where the
                                  recording matches unit `to`'s average (a new unit: on the largest sample),
                                  cut there and added to that unit; one already detected there is not added
                                  twice. Needs `signal` too.
Spikes are named by channel + peak sample (a re-detected spike by its new peak), so edits survive a re-run
of the same pipeline.
Unit labels: groups = {"3": {"0": "good", "1": "mua", "2": "noise"}}. A unit not listed keeps the label it came
in with (an earlier Spike Curation upstream: its metrics' "group"; a renumbered unit takes its label along), or
"unsorted" when it had none; "unsorted" listed explicitly clears a label from upstream.

`based_on` remembers each edited channel's input (signature of its spikes and clusters). When the input of a
channel changes (e.g. its threshold upstream), its moves / merges / splits / labels no longer refer to the
same clusters: they are skipped with a warning (deletions still apply) until the input is back or the edits
are removed.

Per unit the output metrics add: group, firing rate (Hz), ISI violations (% of intervals shorter than the
refractory period), SNR (|template peak| / noise σ from the snippets' baseline), presence ratio, amplitude cutoff
and d′ (nims/modlib/internal/spike/unit_quality.py) next to the clustering's isolation distance / L-ratio / silhouette.

Units without waveforms (spike times only, e.g. the units table of an NWB file): the values that need the spike
shapes (SNR, amplitude cutoff, peak-to-peak) stay empty, and split / realign / add edits are skipped with a warning;
deletions, moves, merges, renumbering and labels work as usual.
"""
from __future__ import annotations

import dataclasses
import zlib

import numpy as np

from nims.api import ClusterData, in_intervals
from nims.modlib.internal.spike.cluster import cluster_labels
from nims.modlib.internal.spike.detect import snippets
from nims.modlib.internal.spike.pca import pca_scores
from nims.modlib.internal.spike.quality import isolation_distance, l_ratio
from nims.modlib.internal.spike.realign import double_detections, realign_peaks, source_row
from nims.modlib.internal.spike.unit_quality import amplitude_cutoff, d_prime, presence_ratio

GROUPS = ("good", "mua", "noise")
UNSORTED = "unsorted"
OP = "Spike Curation"
DOUBLE_MS = 0.2      # a re-detected spike this close to another one is the same event


def incoming_groups(c) -> dict:
    """{channel name: {label: group}} of the units labelled before this block (good / MUA / noise in the input's
    metrics, from a Spike Curation upstream); unlabelled units are left out."""
    out: dict = {}
    for m in c.metrics or []:
        g = str(m.get("group") or UNSORTED)
        if g != UNSORTED and "label" in m:
            out.setdefault(str(m.get("channel")), {})[str(int(m["label"]))] = g
    return out


def channel_index(c, ch) -> np.ndarray:
    return np.flatnonzero(c.spike_channel == ch)


def channel_signature(c, ch) -> str:
    """Content id of a channel's input spikes and clusters (detects upstream changes)."""
    idx = channel_index(c, ch)
    h = zlib.crc32(np.ascontiguousarray(c.peak_index[idx], dtype=np.int64).tobytes())
    if isinstance(c, ClusterData) and len(c.labels) == c.n_spikes:
        h = zlib.crc32(np.ascontiguousarray(c.labels[idx], dtype=np.int64).tobytes(), h)
    return f"{len(idx)}:{h:08x}"


def _find(peak_index: np.ndarray, idx: np.ndarray, peaks) -> np.ndarray:
    """Global spike indices (of this channel's `idx`) whose peak sample is in `peaks`."""
    if len(idx) == 0 or not len(peaks):
        return np.zeros(0, np.int64)
    return idx[np.isin(peak_index[idx], np.asarray(peaks, dtype=np.int64))]


def _projection(c, idx: np.ndarray):
    """Waveforms -> the channel's PCA scores, for spikes cut again (None without scores). A least-squares fit
    on the clustered spikes gives back the clustering's PCA projection (an affine map)."""
    if c.features.ndim != 2 or len(c.features) != c.n_spikes or c.features.shape[1] == 0:
        return None
    sel = idx[c.labels[idx] >= 0]
    if len(sel) < 2:
        return None
    w, f = c.waveforms[sel].astype(np.float64), c.features[sel].astype(np.float64)
    w0, f0 = w.mean(axis=0), f.mean(axis=0)
    b = np.linalg.lstsq(w - w0, f - f0, rcond=None)[0]
    return lambda waves: (np.asarray(waves, np.float64) - w0) @ b + f0


def duration_s(c) -> float:
    d = (c.detection or {}).get("duration_s")
    if d:
        return float(d)
    if c.n_spikes == 0:
        return 0.0
    return float(c.peak_index.max() - min(0, c.peak_index.min())) / c.fs


def snippet_noise(waves: np.ndarray, pre: int) -> float:
    """Noise σ from the start of the snippets (before the spike): median(|x|) / 0.6745."""
    base = waves[:, : max(1, pre // 2)]
    return float(np.median(np.abs(base - np.median(base)))) / 0.6745 if base.size else float("nan")


def unit_metrics(c, idx: np.ndarray, pre: int, refractory_ms: float, dur: float) -> dict:
    """Firing rate, ISI violations, SNR, presence ratio and amplitude cutoff of one unit's spikes (global
    indices `idx`). Rate and presence count the good time only: the recording minus its bad intervals."""
    bad = bad_spans(c, dur)                                 # bad intervals: no spikes were looked for there
    good = dur - sum(b - a for a, b in bad)
    if bad:                                                 # spikes inside them (e.g. units read from a file) do
        t0 = float(getattr(c, "t0", 0.0) or 0.0)            # not count, like in Firing Rate (absolute times, so
        t_abs = t0 + c.peak_index[idx] / c.fs               # the edges give the same answer whatever t0 is)
        idx = idx[~in_intervals(t_abs, [(a + t0, b + t0) for a, b in bad])]
    n = len(idx)
    out = {"rate_hz": round(n / good, 3) if good > 0 else None, "isi_viol": None, "snr": None,
           "presence": None, "amp_cutoff": None}
    if n >= 2:
        t = np.sort(c.peak_index[idx]) / c.fs
        isi = np.diff(t)
        out["isi_viol"] = round(100.0 * float((isi < refractory_ms / 1000.0).sum()) / len(isi), 2)
    if n and c.has_waveforms:
        waves = c.waveforms[idx]
        mean = waves.mean(axis=0)
        sigma = snippet_noise(waves, pre)
        peak = float(np.max(np.abs(mean)))
        out["snr"] = round(peak / sigma, 2) if sigma > 0 else None
        at = int(np.argmax(np.abs(mean)))                   # the template's largest sample: each spike's amplitude
        cut = amplitude_cutoff(np.abs(waves[:, at]))
        out["amp_cutoff"] = None if cut is None else round(cut, 4)
    if good > 0:                                            # on the good time only (bad intervals cut out)
        pr = presence_ratio(good_time(c.peak_index[idx] / c.fs, bad), 0.0, good)
        out["presence"] = None if pr is None else round(pr, 3)
    return out


def bad_spans(c, dur: float) -> list[tuple[float, float]]:
    """The bad intervals of the signal the spikes were detected in (s from its start, merged, within 0..dur): what
    Spike Detection noted, else the spikes' own bad intervals (absolute seconds, e.g. a units table's invalid
    times)."""
    given = (c.detection or {}).get("bad_s")
    if not given:
        t0 = float(getattr(c, "t0", 0.0) or 0.0)
        given = [(float(a) - t0, float(b) - t0) for a, b in getattr(c, "bad_intervals", None) or []]
    spans = sorted((max(0.0, float(a)), min(dur, float(b))) for a, b in given)
    out = []
    for a, b in spans:
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def good_time(t: np.ndarray, bad: list[tuple[float, float]]) -> np.ndarray:
    """Times (s from the start) on the good time axis: the bad intervals before each one cut out."""
    t = np.asarray(t, float)
    shift = np.zeros_like(t)
    for a, b in bad:
        shift += np.clip(t - a, 0.0, b - a)
    return t - shift


def _cluster_rows(c, labels, keep, ch, n_pcs: int) -> list[dict]:
    """Quality rows of one channel after editing (isolation distance / L-ratio on the PCA scores)."""
    idx = channel_index(c, ch)
    idx = idx[keep[idx] & (labels[idx] >= 0)]
    if len(idx) == 0:
        return []
    lab = labels[idx]
    feats = c.features[idx][:, :n_pcs] if c.features.ndim == 2 and len(c.features) == c.n_spikes else \
        np.zeros((len(idx), 0))
    rows = []
    for k in sorted(set(lab.tolist())):
        m = lab == k
        mean = c.waveforms[idx[m]].mean(axis=0) if c.has_waveforms else None
        iso = isolation_distance(feats, lab, k) if feats.shape[1] else float("nan")
        lr = l_ratio(feats, lab, k) if feats.shape[1] else float("nan")
        p2p = None if mean is None else round(float(mean.max() - mean.min()), 2)
        rows.append(dict(label=int(k), n=int(m.sum()), p2p=p2p, iso=iso, lratio=lr, sil=None))
    return rows


def _realign(cur, x, e: dict, ch, idx, labels, keep, cache: dict, counts: dict):
    """Apply one "realign" edit to `cur` (its own copy of the arrays); False without the detection's signal.
    cache: per channel, the signal row and the PCA projection (from the spikes as clustered)."""
    if ch not in cache:
        cache[ch] = (source_row(x, cur, ch, idx), _projection(cur, idx))
    row, proj = cache[ch]
    if row is None:
        return False
    hit = _find(cur.peak_index, idx, e.get("peaks", []))
    hit = hit[keep[hit]]
    if not len(hit):
        return True
    to = int(e["to"])
    unit = idx[keep[idx] & (labels[idx] == to) & ~np.isin(idx, hit)]
    template = cur.waveforms[unit if len(unit) else hit].mean(axis=0)   # a new unit: the picked spikes' own
    shift = max(1, round(float(e.get("within_ms", 1.0)) / 1000 * cur.fs))
    data = x.data[row]
    new = realign_peaks(data, cur.peak_index[hit], template, cur.pre, cur.post, shift)
    others = idx[keep[idx] & ~np.isin(idx, hit)]
    dup = double_detections(new, cur.peak_index[others], max(1, round(DOUBLE_MS / 1000 * cur.fs)))
    keep[hit[dup]] = False
    moved, new = hit[~dup], new[~dup]
    cur.peak_index[moved] = new
    cur.waveforms[moved] = snippets(data, new, cur.pre, cur.post)
    if proj is not None:
        cur.features[moved] = proj(cur.waveforms[moved])
    labels[moved] = to
    counts["realign"] += int(len(moved))
    counts["double"] += int(dup.sum())
    return True


def _add(cur, x, e: dict, ch, idx, labels, keep, cache: dict, counts: dict):
    """Apply one "add" edit: (cur, labels, keep) with the new spikes appended, or None without the signal."""
    if ch not in cache:
        cache[ch] = (source_row(x, cur, ch, idx), _projection(cur, idx))
    row, proj = cache[ch]
    if row is None:
        return None
    data = x.data[row]
    to = int(e["to"])
    shift = max(1, round(float(e.get("within_ms", 0.5)) / 1000 * cur.fs))
    pk = np.asarray(e.get("peaks", []), np.int64)
    pk = pk[(pk - cur.pre - shift >= 0) & (pk + cur.post + shift <= len(data))]
    unit = idx[keep[idx] & (labels[idx] == to)]
    if len(unit):
        pk = realign_peaks(data, pk, cur.waveforms[unit].mean(axis=0), cur.pre, cur.post, shift)
    elif len(pk):                   # a new unit: on the largest sample nearby
        near = pk[:, None] + np.arange(-shift, shift + 1)[None, :]
        pk = near[np.arange(len(pk)), np.argmax(np.abs(data[near]), axis=1)]
    dup = double_detections(pk, cur.peak_index[idx[keep[idx]]], max(1, round(DOUBLE_MS / 1000 * cur.fs)))
    counts["double"] += int(dup.sum())
    new = pk[~dup]
    if not len(new):
        return cur, labels, keep
    waves = snippets(data, new, cur.pre, cur.post)
    feats = cur.features
    if feats.ndim == 2 and len(feats) == cur.n_spikes:
        f = proj(waves) if proj is not None else np.zeros((len(new), feats.shape[1]))
        feats = np.vstack([feats, f.astype(feats.dtype, copy=False)])
    cur = dataclasses.replace(cur, peak_index=np.append(cur.peak_index, new),
                              waveforms=np.concatenate([cur.waveforms, waves.astype(cur.waveforms.dtype)]),
                              spike_channel=np.append(cur.spike_channel, np.full(len(new), ch)), features=feats)
    counts["add"] += int(len(new))
    return cur, np.append(labels, np.full(len(new), to)), np.append(keep, np.ones(len(new), bool))


def keep_groups(c: ClusterData, keep, op: str = "Unit Filter") -> ClusterData:
    """Only the units whose label is in `keep` ({"good", "mua", "unsorted", "noise"}); not clustered spikes
    (-1) count as "unsorted". The units keep their numbers and metrics rows."""
    keep = {str(g) for g in keep}
    group = {(m.get("channel"), int(m.get("label", -2))): str(m.get("group") or UNSORTED) for m in c.metrics}
    labels = c.labels.astype(np.int64)
    ok = np.ones(c.n_spikes, bool)
    for ch in c.channels:
        idx = channel_index(c, ch)
        if not len(idx):
            continue
        for k in np.unique(labels[idx]).tolist():
            if group.get((ch, int(k)), UNSORTED) not in keep:
                ok[idx[labels[idx] == k]] = False
    metrics = [m for m in c.metrics if str(m.get("group") or UNSORTED) in keep]
    fields = c.spike_fields()
    for k in ("waveforms", "spike_channel", "peak_index"):
        fields[k] = fields[k][ok]
    dropped = sorted({g for g in group.values() if g not in keep})
    fields["history"] = list(c.history) + [dict(op=op, kept=sorted(keep), units=len(metrics),
                                                removed_units=len(c.metrics) - len(metrics),
                                                removed_spikes=int((~ok).sum()), removed_labels=dropped)]
    feats = c.features[ok] if len(c.features) == c.n_spikes else c.features
    return ClusterData(labels=labels[ok], features=feats, metrics=metrics, clustering=dict(c.clustering or {}),
                       **fields)


def apply_curation(c: ClusterData, edits: list, groups: dict, based_on: dict,
                   refractory_ms: float = 1.5, warn=None, signal=None) -> ClusterData:
    """The curated ClusterData (see the module docstring). `warn(text)` reports skipped edits. `signal`: the
    recording Spike Detection got, for "realign" / "add" edits (waveforms are cut from it)."""
    if not isinstance(c, ClusterData) or len(c.labels) != c.n_spikes:
        raise ValueError("Spike Curation needs clustered spikes (connect Spike Clustering's 'clusters').")
    labels = c.labels.astype(np.int64).copy()
    keep = np.ones(c.n_spikes, bool)
    by_name = {str(ch): ch for ch in c.channels}
    stale = {name for name, sig in (based_on or {}).items()
             if name in by_name and sig != channel_signature(c, by_name[name])}
    edited, counts = set(), {"delete": 0, "move": 0, "merge": 0, "split": 0, "realign": 0, "double": 0, "add": 0,
                             "renumber": 0}
    skipped = no_signal = no_waves = 0
    waveless = not c.has_waveforms
    cur, cache = c, {}      # cur: c, or a copy with re-detected / added spikes
    inherited = incoming_groups(c)   # {channel name: {label: group}} from an earlier curation upstream
    for e in edits or []:
        name = str(e.get("ch"))
        ch = by_name.get(name)
        if ch is None:
            skipped += 1
            continue
        op = e.get("op")
        idx = channel_index(cur, ch)
        if op == "delete":
            hit = _find(cur.peak_index, idx, e.get("peaks", []))
            keep[hit] = False
            counts["delete"] += int(len(hit))
            edited.add(ch)
            continue
        if name in stale:
            skipped += 1
            continue
        if waveless and op in ("split", "realign", "add"):   # they work on the spike shapes
            no_waves += 1
            continue
        if op == "move":
            hit = _find(cur.peak_index, idx, e.get("peaks", []))
            labels[hit] = int(e["to"])
            counts["move"] += int(len(hit))
        elif op == "realign":
            if cur is c:
                feats = c.features.copy() if len(c.features) == c.n_spikes else c.features
                cur = dataclasses.replace(c, peak_index=c.peak_index.copy(), waveforms=c.waveforms.copy(),
                                          features=feats)
            if not _realign(cur, signal, e, ch, idx, labels, keep, cache, counts):
                no_signal += 1
                continue
        elif op == "add":
            done = _add(cur, signal, e, ch, idx, labels, keep, cache, counts)
            if done is None:
                no_signal += 1
                continue
            cur, labels, keep = done
        elif op == "merge":
            ks = [int(k) for k in e.get("clusters", [])]
            if len(ks) >= 2:
                sel = idx[np.isin(labels[idx], ks)]
                labels[sel] = min(ks)
                counts["merge"] += 1
        elif op == "split":
            k, n = int(e["cluster"]), max(2, int(e.get("n", 2)))
            sel = idx[(labels[idx] == k) & keep[idx]]
            if len(sel) >= n:
                n_pcs = max(1, min(3, cur.waveforms.shape[1]))
                sub = cluster_labels(pca_scores(cur.waveforms[sel].astype(np.float64), n_pcs), "KMeans", n)
                top = int(labels[idx].max())
                labels[sel] = np.where(sub == 0, k, top + sub)
                counts["split"] += 1
        elif op == "renumber":
            k, to = int(e["cluster"]), int(e["to"])
            if k != to and to >= 0:
                a, b = idx[labels[idx] == k], idx[labels[idx] == to]
                labels[a], labels[b] = to, k
                g = inherited.get(name, {})
                mine, theirs = g.pop(str(k), None), g.pop(str(to), None)
                if mine:
                    g[str(to)] = mine
                if theirs:
                    g[str(k)] = theirs
                counts["renumber"] += 1
        else:
            skipped += 1
            continue
        edited.add(ch)
    if (stale or skipped) and warn is not None:
        if stale:
            warn(f"Spike Curation: the input of channel(s) {', '.join(sorted(stale))} changed since they were "
                 f"curated — their moves / merges / splits / labels are not applied (deletions are). Put the "
                 f"upstream settings back, or remove those edits.")
        elif skipped:
            warn(f"Spike Curation: {skipped} edit(s) could not be applied.")
    if no_waves and warn is not None:
        warn(f"Spike Curation: {no_waves} split / re-detect / add edit(s) not applied — these spikes have no "
             f"waveforms (spike times only, e.g. a units table read from a file).")
    if no_signal and warn is not None:
        warn(f"Spike Curation: {no_signal} re-detection(s) / added spike(s) not applied — they cut waveforms from the "
             f"signal Spike Detection got: connect that signal (e.g. after the filter) to the block's 'signal' "
             f"input.")

    # quality rows: recomputed for edited channels, kept for the others; unit metrics for every unit
    per = (c.clustering or {}).get("per_channel") or {}
    dur = duration_s(c)
    old_rows = {}
    for r in c.metrics:
        old_rows.setdefault(r.get("channel"), []).append(r)
    metrics = []
    for ch in c.channels:
        if ch in edited:
            n_pcs = int((per.get(str(ch)) or {}).get("n_pcs") or c.clustering.get("n_pcs") or 2)
            rows = _cluster_rows(cur, labels, keep, ch, n_pcs)
        else:
            rows = [{k: v for k, v in r.items() if k != "channel"} for r in old_rows.get(ch, [])]
        g = dict(inherited.get(str(ch), {}))
        if str(ch) not in stale:
            g.update((groups or {}).get(str(ch), {}))
        idx = channel_index(cur, ch)
        idx = idx[keep[idx]]
        n_pcs = int((per.get(str(ch)) or {}).get("n_pcs") or (c.clustering or {}).get("n_pcs") or 2)
        clustered = idx[labels[idx] >= 0]
        feats = (cur.features[clustered][:, :n_pcs] if cur.features.ndim == 2 and len(cur.features) == cur.n_spikes
                 else np.zeros((len(clustered), 0)))
        for r in rows:
            unit = idx[labels[idx] == r["label"]]
            r.update(unit_metrics(cur, unit, c.pre, refractory_ms, dur))
            dp = d_prime(feats, labels[clustered], r["label"]) if len(clustered) else None
            r["d_prime"] = None if dp is None else round(dp, 2)
            r["group"] = g.get(str(r["label"]), UNSORTED)
            metrics.append(dict(r, channel=ch))

    record = dict(edits=len(edits or []), deleted=counts["delete"], moved=counts["move"], merges=counts["merge"],
                  splits=counts["split"], realigned=counts["realign"], added=counts["add"], doubles=counts["double"],
                  renumbered=counts["renumber"],
                  refractory_ms=refractory_ms, groups={g: sum(1 for r in metrics if r["group"] == g) for g in GROUPS},
                  skipped_channels=sorted(stale))
    fields = cur.spike_fields()
    for k in ("waveforms", "spike_channel", "peak_index"):
        fields[k] = fields[k][keep]
    fields["history"] = list(c.history) + [dict(op=OP, **record)]
    clustering = dict(c.clustering or {}, curation=record)
    feats = cur.features[keep] if len(cur.features) == cur.n_spikes else cur.features
    return ClusterData(labels=labels[keep], features=feats, metrics=metrics, clustering=clustering, **fields)
